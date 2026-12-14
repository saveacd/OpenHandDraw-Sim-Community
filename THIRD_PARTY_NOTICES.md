# Third-party software and data

The [Apache-2.0 license](LICENSE) covers the project's own code and the original procedural jellyfish example. The animation was generated with [the replay script](examples/replay.py). No font files are bundled.

## Dependencies

- [pyproject.toml](pyproject.toml) lists Python dependencies and build requirements. Review the licenses and notices of the exact packages and platform wheels you distribute, including embedded libraries in OpenCV, Pillow and other binaries.
- The optional native drawing path uses a separately installed Krita, its Qt/PyQt environment, brush resources, X11/Xvfb and Python Xlib. Recording can require FFmpeg. These carry independent terms. Review applicable GPL, LGPL and other obligations for your versions, linkage and distribution before shipping a plugin, container or application bundle.
- Android development requires external build tools and SDKs under their respective licenses.
- The [algorithm references](third_party/manifests/external_algorithms_manifest.json) describe research ideas and implementation context. A citation grants no rights to upstream code, datasets or weights. CoTracker and its non-commercial weights are excluded.

## Data and model services

No artist footage, tutorial books, external benchmark artwork, provider credentials or pretrained model weights are supplied. Identifiers in research tools may refer to separately generated local releases. Some experiments require these inputs to be provided independently.

Use sources you have permission to process. Review source rights, privacy and provider terms before uploading anything or sharing derived knowledge, snippets, logs, frames or recordings. This repository's license does not grant rights to third-party inputs or services.
