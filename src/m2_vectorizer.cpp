#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace ohd {

struct Point2D {
    double x;
    double y;
};

struct RawChain {
    int chain_id;
    int start_node;
    int end_node;
    std::vector<std::pair<int, int>> pixels; // (y, x)
    std::vector<double> widths;
    std::vector<double> darkness;
};

struct MergedStroke {
    int merged_index;
    std::vector<double> xs;
    std::vector<double> ys;
    std::vector<double> widths;
    std::vector<double> darkness;
    double confidence;
    std::vector<int> source_chains;
};

static inline bool in_bounds(int y, int x, int h, int w) {
    return y >= 0 && y < h && x >= 0 && x < w;
}

static int skeleton_degree(const uint8_t* skel, int h, int w, int y, int x) {
    static const int dy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static const int dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    int deg = 0;
    for (int k = 0; k < 8; ++k) {
        int ny = y + dy[k];
        int nx = x + dx[k];
        if (in_bounds(ny, nx, h, w) && skel[ny * w + nx] > 0) {
            ++deg;
        }
    }
    return deg;
}

// Returns unit vector pointing OUTWARD from chain endpoint (away from chain interior)
static Point2D estimate_end_tangent(const std::vector<std::pair<int, int>>& pts, bool at_end, int lookback) {
    int n = static_cast<int>(pts.size());
    if (n < 2) {
        return {1.0, 0.0};
    }
    int step = std::min(std::max(1, lookback), n - 1);
    double dx = 0.0, dy = 0.0;
    if (at_end) {
        dy = static_cast<double>(pts[n - 1].first - pts[n - 1 - step].first);
        dx = static_cast<double>(pts[n - 1].second - pts[n - 1 - step].second);
    } else {
        dy = static_cast<double>(pts[0].first - pts[step].first);
        dx = static_cast<double>(pts[0].second - pts[step].second);
    }
    double norm = std::hypot(dx, dy);
    if (norm < 1e-9) {
        return {1.0, 0.0};
    }
    return {dx / norm, dy / norm};
}

static void mask_and_interpolate_junction_widths(
    std::vector<double>& widths,
    int n_pts,
    bool start_is_junction,
    bool end_is_junction,
    double median_filter_radius
) {
    if (n_pts <= 0) return;
    double mean_w = 0.0;
    for (double v : widths) mean_w += v;
    mean_w /= static_cast<double>(n_pts);
    int mask_len = std::min(n_pts / 3, std::max(1, static_cast<int>(std::ceil(mean_w * 0.9))));

    if (start_is_junction && n_pts > 2 * mask_len + 1) {
        double anchor = widths[mask_len];
        for (int i = 0; i < mask_len; ++i) {
            widths[i] = anchor;
        }
    }
    if (end_is_junction && n_pts > 2 * mask_len + 1) {
        double anchor = widths[n_pts - 1 - mask_len];
        for (int i = n_pts - mask_len; i < n_pts; ++i) {
            widths[i] = anchor;
        }
    }

    int rad = std::max(0, static_cast<int>(std::round(median_filter_radius)));
    if (rad > 0 && n_pts >= 3) {
        std::vector<double> filtered(n_pts);
        std::vector<double> window;
        window.reserve(2 * rad + 1);
        for (int i = 0; i < n_pts; ++i) {
            window.clear();
            int lo = std::max(0, i - rad);
            int hi = std::min(n_pts - 1, i + rad);
            for (int j = lo; j <= hi; ++j) window.push_back(widths[j]);
            std::nth_element(window.begin(), window.begin() + window.size() / 2, window.end());
            filtered[i] = window[window.size() / 2];
        }
        widths.swap(filtered);
    }
}

py::dict extract_and_merge_strokes(
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> skeleton_arr,
    py::array_t<float, py::array::c_style | py::array::forcecast> dist_arr,
    py::array_t<float, py::array::c_style | py::array::forcecast> darkness_arr,
    double junction_cluster_radius,
    int tangent_lookback,
    double cos_angle_threshold,
    double max_bridge_gap_px,
    double width_diff_weight,
    double darkness_diff_weight,
    double median_width_radius
) {
    auto skel_buf = skeleton_arr.request();
    auto dist_buf = dist_arr.request();
    auto dark_buf = darkness_arr.request();
    if (skel_buf.ndim != 2 || dist_buf.ndim != 2 || dark_buf.ndim != 2) {
        throw std::runtime_error("All input arrays must be 2D (H, W).");
    }
    const int h = static_cast<int>(skel_buf.shape[0]);
    const int w = static_cast<int>(skel_buf.shape[1]);
    if (dist_buf.shape[0] != h || dist_buf.shape[1] != w ||
        dark_buf.shape[0] != h || dark_buf.shape[1] != w) {
        throw std::runtime_error("dist_arr and darkness_arr must match skeleton_arr shape.");
    }

    const uint8_t* skel = static_cast<const uint8_t*>(skel_buf.ptr);
    const float* dist = static_cast<const float*>(dist_buf.ptr);
    const float* dark = static_cast<const float*>(dark_buf.ptr);

    // 1. Identify special pixels (endpoints deg <= 1, junctions deg >= 3)
    std::vector<int> pixel_node_id(h * w, -1);
    std::vector<uint8_t> is_special(h * w, 0);
    std::vector<std::pair<int, int>> junction_pixels;
    std::vector<std::pair<int, int>> endpoint_pixels;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (skel[y * w + x] == 0) continue;
            int deg = skeleton_degree(skel, h, w, y, x);
            if (deg != 2) {
                is_special[y * w + x] = 1;
                if (deg >= 3) {
                    junction_pixels.emplace_back(y, x);
                } else {
                    endpoint_pixels.emplace_back(y, x);
                }
            }
        }
    }

    // 2. Cluster nearby junction pixels within junction_cluster_radius into graph nodes
    struct GraphNode {
        int node_id;
        double cx;
        double cy;
        bool is_junction;
        int pixel_count;
        std::string junction_type; // ENDPOINT, T_JUNCTION, X_JUNCTION, Y_JUNCTION, MULTI_JUNCTION
    };
    std::vector<GraphNode> nodes;
    double r_sq = std::max(1.5, junction_cluster_radius) * std::max(1.5, junction_cluster_radius);

    std::vector<uint8_t> j_visited(junction_pixels.size(), 0);
    for (size_t i = 0; i < junction_pixels.size(); ++i) {
        if (j_visited[i]) continue;
        int nid = static_cast<int>(nodes.size());
        std::deque<size_t> q;
        q.push_back(i);
        j_visited[i] = 1;
        double sum_x = 0.0, sum_y = 0.0;
        int cnt = 0;
        while (!q.empty()) {
            size_t cur = q.front();
            q.pop_front();
            int cy = junction_pixels[cur].first;
            int cx = junction_pixels[cur].second;
            pixel_node_id[cy * w + cx] = nid;
            sum_x += cx;
            sum_y += cy;
            ++cnt;
            for (size_t j = 0; j < junction_pixels.size(); ++j) {
                if (j_visited[j]) continue;
                double dy = static_cast<double>(junction_pixels[j].first - cy);
                double dx = static_cast<double>(junction_pixels[j].second - cx);
                if (dx * dx + dy * dy <= r_sq) {
                    j_visited[j] = 1;
                    q.push_back(j);
                }
            }
        }
        nodes.push_back({nid, sum_x / cnt, sum_y / cnt, true, cnt, "MULTI_JUNCTION"});
    }

    for (const auto& ep : endpoint_pixels) {
        int nid = static_cast<int>(nodes.size());
        pixel_node_id[ep.first * w + ep.second] = nid;
        nodes.push_back({nid, static_cast<double>(ep.second), static_cast<double>(ep.first), false, 1, "ENDPOINT"});
    }

    // 3. Trace all chains between nodes, plus closed loops
    static const int dy8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static const int dx8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};

    std::vector<uint8_t> visited_regular(h * w, 0);
    std::set<std::pair<int, int>> used_special_edges;
    std::vector<RawChain> chains;

    auto make_edge_key = [](int a, int b) {
        return a < b ? std::make_pair(a, b) : std::make_pair(b, a);
    };

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int idx0 = y * w + x;
            if (skel[idx0] == 0 || !is_special[idx0]) continue;
            int start_nid = pixel_node_id[idx0];

            for (int k = 0; k < 8; ++k) {
                int ny = y + dy8[k];
                int nx = x + dx8[k];
                if (!in_bounds(ny, nx, h, w)) continue;
                int nidx = ny * w + nx;
                if (skel[nidx] == 0) continue;

                if (is_special[nidx]) {
                    int end_nid = pixel_node_id[nidx];
                    if (end_nid == start_nid) continue;
                    auto ekey = make_edge_key(idx0, nidx);
                    if (used_special_edges.count(ekey)) continue;
                    used_special_edges.insert(ekey);

                    RawChain ch;
                    ch.chain_id = static_cast<int>(chains.size());
                    ch.start_node = start_nid;
                    ch.end_node = end_nid;
                    ch.pixels = {{y, x}, {ny, nx}};
                    for (const auto& p : ch.pixels) {
                        int pidx = p.first * w + p.second;
                        ch.widths.push_back(std::max(1.0, 2.0 * static_cast<double>(dist[pidx])));
                        ch.darkness.push_back(static_cast<double>(dark[pidx]));
                    }
                    chains.push_back(std::move(ch));
                } else if (!visited_regular[nidx]) {
                    RawChain ch;
                    ch.chain_id = static_cast<int>(chains.size());
                    ch.start_node = start_nid;
                    ch.end_node = start_nid;
                    ch.pixels.emplace_back(y, x);

                    int cy = ny, cx = nx;
                    int py = y, px = x;
                    while (true) {
                        int cidx = cy * w + cx;
                        ch.pixels.emplace_back(cy, cx);
                        if (is_special[cidx]) {
                            ch.end_node = pixel_node_id[cidx];
                            break;
                        }
                        visited_regular[cidx] = 1;
                        int next_y = -1, next_x = -1;
                        int best_pri = 99;
                        for (int m = 0; m < 8; ++m) {
                            int ty = cy + dy8[m];
                            int tx = cx + dx8[m];
                            if (!in_bounds(ty, tx, h, w)) continue;
                            if (ty == py && tx == px) continue;
                            int tidx = ty * w + tx;
                            if (skel[tidx] == 0) continue;
                            if (!is_special[tidx] && visited_regular[tidx]) continue;
                            if (is_special[tidx] && pixel_node_id[tidx] == start_nid && ch.pixels.size() <= 2) {
                                continue;
                            }
                            int pri = (std::abs(dy8[m]) + std::abs(dx8[m]) == 1) ? 1 : 2;
                            if (is_special[tidx]) pri += 2;
                            if (pri < best_pri) {
                                best_pri = pri;
                                next_y = ty;
                                next_x = tx;
                            }
                        }
                        if (next_y < 0) {
                            int nid = static_cast<int>(nodes.size());
                            nodes.push_back({nid, static_cast<double>(cx), static_cast<double>(cy), false, 1, "ENDPOINT"});
                            ch.end_node = nid;
                            break;
                        }
                        py = cy;
                        px = cx;
                        cy = next_y;
                        cx = next_x;
                    }

                    for (const auto& p : ch.pixels) {
                        int pidx = p.first * w + p.second;
                        ch.widths.push_back(std::max(1.0, 2.0 * static_cast<double>(dist[pidx])));
                        ch.darkness.push_back(static_cast<double>(dark[pidx]));
                    }
                    bool s_junc = nodes[ch.start_node].is_junction;
                    bool e_junc = nodes[ch.end_node].is_junction;
                    mask_and_interpolate_junction_widths(
                        ch.widths, static_cast<int>(ch.widths.size()), s_junc, e_junc, median_width_radius
                    );
                    chains.push_back(std::move(ch));
                }
            }
        }
    }

    // 4. Trace pure closed loops (degree-2 cycles)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int idx0 = y * w + x;
            if (skel[idx0] == 0 || is_special[idx0] || visited_regular[idx0]) continue;
            int nid = static_cast<int>(nodes.size());
            nodes.push_back({nid, static_cast<double>(x), static_cast<double>(y), false, 1, "LOOP_ANCHOR"});

            RawChain ch;
            ch.chain_id = static_cast<int>(chains.size());
            ch.start_node = nid;
            ch.end_node = nid;

            int cy = y, cx = x;
            int py = -1, px = -1;
            while (true) {
                int cidx = cy * w + cx;
                visited_regular[cidx] = 1;
                ch.pixels.emplace_back(cy, cx);
                int next_y = -1, next_x = -1;
                for (int m = 0; m < 8; ++m) {
                    int ty = cy + dy8[m];
                    int tx = cx + dx8[m];
                    if (!in_bounds(ty, tx, h, w)) continue;
                    if (ty == py && tx == px) continue;
                    int tidx = ty * w + tx;
                    if (skel[tidx] == 0 || is_special[tidx] || visited_regular[tidx]) continue;
                    next_y = ty;
                    next_x = tx;
                    break;
                }
                if (next_y < 0) break;
                py = cy;
                px = cx;
                cy = next_y;
                cx = next_x;
            }
            if (ch.pixels.size() > 2) {
                ch.pixels.push_back(ch.pixels.front());
            }
            for (const auto& p : ch.pixels) {
                int pidx = p.first * w + p.second;
                ch.widths.push_back(std::max(1.0, 2.0 * static_cast<double>(dist[pidx])));
                ch.darkness.push_back(static_cast<double>(dark[pidx]));
            }
            mask_and_interpolate_junction_widths(
                ch.widths, static_cast<int>(ch.widths.size()), false, false, median_width_radius
            );
            chains.push_back(std::move(ch));
        }
    }

    // 5. Build half-ends and classify junctions (Noris et al. 2013 / Kanizsa 2.1D T/X/Y-junction topology!)
    struct HalfEnd {
        int chain_id;
        int end_side; // 0 = start, 1 = end
        int node_id;
        double x;
        double y;
        Point2D outward_tangent;
        double end_width;
        double end_darkness;
    };

    const int n_chains = static_cast<int>(chains.size());
    std::vector<HalfEnd> half_ends;
    half_ends.reserve(2 * n_chains);
    std::vector<std::vector<int>> node_incident_hes(nodes.size());

    for (int c = 0; c < n_chains; ++c) {
        const auto& ch = chains[c];
        Point2D t0 = estimate_end_tangent(ch.pixels, false, tangent_lookback);
        Point2D t1 = estimate_end_tangent(ch.pixels, true, tangent_lookback);
        int he0 = static_cast<int>(half_ends.size());
        half_ends.push_back({
            c, 0, ch.start_node,
            static_cast<double>(ch.pixels.front().second),
            static_cast<double>(ch.pixels.front().first),
            t0, ch.widths.front(), ch.darkness.front()
        });
        node_incident_hes[ch.start_node].push_back(he0);

        int he1 = static_cast<int>(half_ends.size());
        half_ends.push_back({
            c, 1, ch.end_node,
            static_cast<double>(ch.pixels.back().second),
            static_cast<double>(ch.pixels.back().first),
            t1, ch.widths.back(), ch.darkness.back()
        });
        node_incident_hes[ch.end_node].push_back(he1);
    }

    struct TJunctionEvent {
        int node_id;
        int bar_chain_a;
        int bar_chain_b;
        std::vector<int> stem_chains;
        double bar_collinearity;
    };
    std::vector<TJunctionEvent> t_junctions;

    for (size_t nid = 0; nid < nodes.size(); ++nid) {
        if (!nodes[nid].is_junction) continue;
        const auto& inc = node_incident_hes[nid];
        int deg = static_cast<int>(inc.size());
        if (deg < 3) {
            nodes[nid].junction_type = "L_CORNER";
            continue;
        }
        // Find best collinear pair at this junction (dot(t_a, t_b) ~ -1 => opp_cos ~ +1)
        double best_opp = -2.0;
        int best_u = -1, best_v = -1;
        for (int a = 0; a < deg; ++a) {
            for (int b = a + 1; b < deg; ++b) {
                const auto& ha = half_ends[inc[a]];
                const auto& hb = half_ends[inc[b]];
                if (ha.chain_id == hb.chain_id) continue;
                double opp = -(ha.outward_tangent.x * hb.outward_tangent.x +
                               ha.outward_tangent.y * hb.outward_tangent.y);
                if (opp > best_opp) {
                    best_opp = opp;
                    best_u = a;
                    best_v = b;
                }
            }
        }

        if (deg >= 4 && best_opp >= 0.76) {
            // Check if remaining branches also form a collinear crossing pair -> X_JUNCTION!
            double second_opp = -2.0;
            for (int a = 0; a < deg; ++a) {
                if (a == best_u || a == best_v) continue;
                for (int b = a + 1; b < deg; ++b) {
                    if (b == best_u || b == best_v) continue;
                    const auto& ha = half_ends[inc[a]];
                    const auto& hb = half_ends[inc[b]];
                    if (ha.chain_id == hb.chain_id) continue;
                    double opp = -(ha.outward_tangent.x * hb.outward_tangent.x +
                                   ha.outward_tangent.y * hb.outward_tangent.y);
                    second_opp = std::max(second_opp, opp);
                }
            }
            if (second_opp >= 0.74) {
                nodes[nid].junction_type = "X_JUNCTION";
                continue;
            }
        }

        if (best_opp >= 0.78 && best_u >= 0 && best_v >= 0) {
            // Check whether third branch(es) meet at non-collinear angle -> T_JUNCTION (bar occludes/anchors stem)
            // vs acute convergence -> Y_JUNCTION (hair tip convergence)
            const auto& ha = half_ends[inc[best_u]];
            const auto& hb = half_ends[inc[best_v]];
            std::vector<int> stems;
            bool has_transverse_stem = false;
            for (int k = 0; k < deg; ++k) {
                if (k == best_u || k == best_v) continue;
                const auto& hk = half_ends[inc[k]];
                double align_a = std::abs(hk.outward_tangent.x * ha.outward_tangent.x +
                                          hk.outward_tangent.y * ha.outward_tangent.y);
                stems.push_back(hk.chain_id);
                if (align_a < 0.75) {
                    has_transverse_stem = true;
                }
            }
            if (has_transverse_stem) {
                nodes[nid].junction_type = "T_JUNCTION";
                t_junctions.push_back({
                    static_cast<int>(nid),
                    ha.chain_id,
                    hb.chain_id,
                    stems,
                    best_opp
                });
            } else {
                nodes[nid].junction_type = "Y_JUNCTION";
            }
        } else {
            nodes[nid].junction_type = "Y_JUNCTION";
        }
    }

    // 6. Build endpoint pairing candidates across junctions AND across small broken gaps
    struct CandidatePair {
        int he_a;
        int he_b;
        double cost;
        double alignment_cos;
        double gap_px;
    };
    std::vector<CandidatePair> candidates;

    const int n_he = static_cast<int>(half_ends.size());
    // Tile size >= bridge radius. Same-junction endpoints are also included
    // explicitly as their junction cluster can be wider than the bridge radius.
    const bool bounded_bridge = std::isfinite(max_bridge_gap_px) && max_bridge_gap_px >= 0.0;
    const double cell_size = std::max(1.0, max_bridge_gap_px);
    using Cell = std::pair<int, int>;
    const auto cell_of = [cell_size](const HalfEnd& endpoint) -> Cell {
        return {static_cast<int>(endpoint.x / cell_size), static_cast<int>(endpoint.y / cell_size)};
    };
    std::map<Cell, std::vector<int>> grid;
    if (bounded_bridge) {
        for (int i = 0; i < n_he; ++i) grid[cell_of(half_ends[i])].push_back(i);
    }
    std::vector<int> near;
    for (int i = 0; i < n_he; ++i) {
        const auto& a = half_ends[i];
        near.clear();
        if (bounded_bridge) {
            const auto [cx, cy] = cell_of(a);
            const auto gather = [&near, i](const std::vector<int>& ids) {
                near.insert(near.end(), std::upper_bound(ids.begin(), ids.end(), i), ids.end());
            };
            gather(node_incident_hes[a.node_id]);
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const auto bucket = grid.find({cx + dx, cy + dy});
                    if (bucket != grid.end()) gather(bucket->second);
                }
            }
            // Preserve original traversal order for equal-cost candidates.
            std::sort(near.begin(), near.end());
            near.erase(std::unique(near.begin(), near.end()), near.end());
        } else {
            for (int j = i + 1; j < n_he; ++j) near.push_back(j);
        }
        for (int j : near) {
            const auto& b = half_ends[j];
            if (a.chain_id == b.chain_id) continue;

            bool same_junction = (a.node_id == b.node_id);
            double gap = std::hypot(b.x - a.x, b.y - a.y);
            if (!same_junction && gap > max_bridge_gap_px) continue;

            double opp_cos = -(a.outward_tangent.x * b.outward_tangent.x +
                               a.outward_tangent.y * b.outward_tangent.y);
            if (opp_cos < cos_angle_threshold) continue;

            double chord_penalty = 0.0;
            if (!same_junction && gap > 1.5) {
                double vx = (b.x - a.x) / gap;
                double vy = (b.y - a.y) / gap;
                double ca = a.outward_tangent.x * vx + a.outward_tangent.y * vy;
                double cb = -(b.outward_tangent.x * vx + b.outward_tangent.y * vy);
                if (ca < cos_angle_threshold || cb < cos_angle_threshold) continue;
                chord_penalty = (1.0 - 0.5 * (ca + cb)) + 0.08 * gap;
            }

            double w_rel = std::abs(a.end_width - b.end_width) / std::max(1.5, 0.5 * (a.end_width + b.end_width));
            double d_diff = std::abs(a.end_darkness - b.end_darkness);
            double angle_cost = 1.0 - opp_cos;
            double total_cost = angle_cost + width_diff_weight * w_rel + darkness_diff_weight * d_diff + chord_penalty;

            candidates.push_back({i, j, total_cost, opp_cos, same_junction ? 0.0 : gap});
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const CandidatePair& lhs, const CandidatePair& rhs) {
        return lhs.cost < rhs.cost;
    });

    std::vector<int> he_partner(n_he, -1);
    std::vector<double> he_pair_conf(n_he, 1.0);
    std::vector<int> dsu_parent(n_chains);
    for (int c = 0; c < n_chains; ++c) dsu_parent[c] = c;
    auto find_root = [&](int x) {
        while (dsu_parent[x] != x) {
            dsu_parent[x] = dsu_parent[dsu_parent[x]];
            x = dsu_parent[x];
        }
        return x;
    };

    py::list ambiguous_junctions;
    for (const auto& cand : candidates) {
        if (he_partner[cand.he_a] != -1 || he_partner[cand.he_b] != -1) {
            if (cand.cost < 0.45) {
                py::dict alt;
                alt["chain_a"] = half_ends[cand.he_a].chain_id;
                alt["chain_b"] = half_ends[cand.he_b].chain_id;
                alt["cost"] = cand.cost;
                alt["alignment_cos"] = cand.alignment_cos;
                alt["gap_px"] = cand.gap_px;
                ambiguous_junctions.append(alt);
            }
            continue;
        }
        int ra = find_root(half_ends[cand.he_a].chain_id);
        int rb = find_root(half_ends[cand.he_b].chain_id);
        if (ra == rb) continue;
        dsu_parent[ra] = rb;
        he_partner[cand.he_a] = cand.he_b;
        he_partner[cand.he_b] = cand.he_a;
        double conf = std::clamp(1.0 - 0.6 * cand.cost, 0.25, 0.99);
        he_pair_conf[cand.he_a] = conf;
        he_pair_conf[cand.he_b] = conf;
    }

    // 7. Assemble merged long strokes and map raw chain_id -> merged_stroke_index
    std::vector<uint8_t> chain_emitted(n_chains, 0);
    std::vector<int> chain_to_merged(n_chains, -1);
    std::vector<MergedStroke> merged_strokes;

    auto append_chain = [&](MergedStroke& dst, int cid, bool reverse_dir) {
        const auto& ch = chains[cid];
        int m = static_cast<int>(ch.pixels.size());
        int start_idx = dst.xs.empty() ? 0 : 1;
        if (!reverse_dir) {
            if (!dst.xs.empty()) {
                double dist_jump = std::hypot(
                    ch.pixels[0].second - dst.xs.back(),
                    ch.pixels[0].first - dst.ys.back()
                );
                if (dist_jump > 1.5) start_idx = 0;
            }
            for (int k = start_idx; k < m; ++k) {
                dst.xs.push_back(static_cast<double>(ch.pixels[k].second));
                dst.ys.push_back(static_cast<double>(ch.pixels[k].first));
                dst.widths.push_back(ch.widths[k]);
                dst.darkness.push_back(ch.darkness[k]);
            }
        } else {
            if (!dst.xs.empty()) {
                double dist_jump = std::hypot(
                    ch.pixels[m - 1].second - dst.xs.back(),
                    ch.pixels[m - 1].first - dst.ys.back()
                );
                if (dist_jump > 1.5) start_idx = 0;
            }
            for (int k = m - 1 - start_idx; k >= 0; --k) {
                dst.xs.push_back(static_cast<double>(ch.pixels[k].second));
                dst.ys.push_back(static_cast<double>(ch.pixels[k].first));
                dst.widths.push_back(ch.widths[k]);
                dst.darkness.push_back(ch.darkness[k]);
            }
        }
        dst.source_chains.push_back(cid);
    };

    for (int c = 0; c < n_chains; ++c) {
        if (chain_emitted[c]) continue;
        int cur_he = 2 * c;
        if (he_partner[2 * c] != -1 && he_partner[2 * c + 1] != -1) {
            int probe_he = 2 * c;
            while (he_partner[probe_he] != -1) {
                int matched = he_partner[probe_he];
                int other_side = (matched % 2 == 0) ? (matched + 1) : (matched - 1);
                probe_he = other_side;
                if (probe_he == 2 * c) break;
            }
            cur_he = probe_he;
        } else if (he_partner[2 * c] != -1) {
            cur_he = 2 * c + 1;
        }

        MergedStroke ms;
        ms.merged_index = static_cast<int>(merged_strokes.size());
        ms.confidence = 0.95;
        double conf_sum = 0.0;
        int conf_cnt = 0;

        int walk_he = cur_he;
        while (true) {
            int cid = walk_he / 2;
            if (chain_emitted[cid]) break;
            chain_emitted[cid] = 1;
            bool entered_at_end = (walk_he % 2 == 1);
            append_chain(ms, cid, entered_at_end);
            int exit_he = entered_at_end ? (2 * cid) : (2 * cid + 1);
            int next_entry_he = he_partner[exit_he];
            if (next_entry_he == -1) break;
            conf_sum += he_pair_conf[exit_he];
            ++conf_cnt;
            walk_he = next_entry_he;
        }
        if (conf_cnt > 0) {
            ms.confidence = conf_sum / conf_cnt;
        }
        if (ms.xs.size() >= 2) {
            int final_idx = static_cast<int>(merged_strokes.size());
            ms.merged_index = final_idx;
            for (int sc : ms.source_chains) {
                chain_to_merged[sc] = final_idx;
            }
            merged_strokes.push_back(std::move(ms));
        }
    }

    // 8. Export T-junction merged-stroke occlusion precedence pairs (bar_merged_idx -> stem_merged_idx)
    py::list t_precedence_list;
    std::set<std::pair<int, int>> seen_prec;
    for (const auto& tj : t_junctions) {
        int m_bar = chain_to_merged[tj.bar_chain_a];
        if (m_bar < 0) m_bar = chain_to_merged[tj.bar_chain_b];
        if (m_bar < 0) continue;
        for (int st_c : tj.stem_chains) {
            int m_stem = chain_to_merged[st_c];
            if (m_stem < 0 || m_stem == m_bar) continue;
            auto pk = std::make_pair(m_bar, m_stem);
            if (seen_prec.count(pk)) continue;
            seen_prec.insert(pk);
            py::dict pd;
            pd["node_id"] = tj.node_id;
            pd["occluding_bar_merged_idx"] = m_bar;
            pd["occluded_stem_merged_idx"] = m_stem;
            pd["collinearity"] = tj.bar_collinearity;
            t_precedence_list.append(pd);
        }
    }

    py::list out_strokes;
    for (const auto& ms : merged_strokes) {
        py::dict s;
        s["merged_index"] = ms.merged_index;
        s["xs"] = ms.xs;
        s["ys"] = ms.ys;
        s["widths"] = ms.widths;
        s["darkness"] = ms.darkness;
        s["confidence"] = ms.confidence;
        s["source_chains"] = ms.source_chains;
        out_strokes.append(s);
    }

    py::list out_nodes;
    for (const auto& nd : nodes) {
        py::dict d;
        d["node_id"] = nd.node_id;
        d["x"] = nd.cx;
        d["y"] = nd.cy;
        d["is_junction"] = nd.is_junction;
        d["pixel_count"] = nd.pixel_count;
        d["junction_type"] = nd.junction_type;
        out_nodes.append(d);
    }

    py::dict result;
    result["strokes"] = out_strokes;
    result["nodes"] = out_nodes;
    result["raw_chain_count"] = n_chains;
    result["merged_stroke_count"] = static_cast<int>(merged_strokes.size());
    result["t_junction_precedence"] = t_precedence_list;
    result["ambiguous_alternatives"] = ambiguous_junctions;
    return result;
}

} // namespace ohd

PYBIND11_MODULE(_m2_vectorizer_cpp, m) {
    m.doc() = "OpenHandDraw-Sim V1.1 C++17 M2 skeleton topology, T/X/Y-junction 2.1D occlusion & stroke continuation optimizer";
    m.def(
        "extract_and_merge_strokes",
        &ohd::extract_and_merge_strokes,
        py::arg("skeleton_arr"),
        py::arg("dist_arr"),
        py::arg("darkness_arr"),
        py::arg("junction_cluster_radius") = 3.0,
        py::arg("tangent_lookback") = 6,
        py::arg("cos_angle_threshold") = 0.65,
        py::arg("max_bridge_gap_px") = 8.0,
        py::arg("width_diff_weight") = 0.35,
        py::arg("darkness_diff_weight") = 0.25,
        py::arg("median_width_radius") = 2.0,
        "Extract skeleton graph, classify T/X/Y junctions, infer 2.1D occlusion precedence, "
        "and merge smooth strokes via joint tangent/width/darkness cost."
    );
}
