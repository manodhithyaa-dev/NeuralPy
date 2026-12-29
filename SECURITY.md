# Security Policy

NumPyForge is a local, CPU-only, pure-NumPy library. This document describes
the supported versions, how to report a vulnerability, and the security
properties and residual risks of the framework.

## Supported versions

| Version | Supported |
| --- | --- |
| 1.0.x | Yes |
| < 1.0 | No |

Only the latest 1.0.x release receives security fixes.

## Reporting a vulnerability

Please report suspected vulnerabilities through the project's **issue tracker**.
Include the version, a minimal reproduction, and the impact you observed. Avoid
posting exploit details for an unpatched issue in public channels beyond what is
needed to reproduce it; the maintainers will coordinate a fix and disclosure.

No security email address is published for this project — use the issue tracker.

## Threat model

NumPyForge is designed to run locally and to load model files that may come from
untrusted sources. The relevant properties, grounded in the source:

* **No network access.** The only runtime dependency is NumPy; the library makes
  no outbound connections.
* **No code execution from model files.** The native format is a `.npz` archive
  loaded with `np.load(..., allow_pickle=False)`
  (`numpyforge/core/serialization.py`). Object arrays and pickle payloads are
  refused by NumPy.
* **No pickle in model archives.** `save_model` writes arrays plus a JSON
  `__meta__` document; it rejects any extension other than `.npz`.

### Model files are untrusted input

Loading validates before it mutates:

* `save_model` rejects non-`.npz` paths.
* `__meta__` is parsed as JSON and must be a JSON object.
* `load_state_dict` validates every key and shape **before** writing any value,
  so a failed load leaves the model unchanged.
* Pruning masks are validated (the parameter exists and the shape matches)
  before being applied.
* Optimizer metadata and state are validated against the model before being
  applied.

### Residual risk

* NumPy itself is trusted; a vulnerability in NumPy applies here.
* `allow_pickle=False` prevents pickle-based code execution, but a malformed
  archive can still exhaust memory or raise an exception.
* Process-based parallelism pickles models/experts *in memory* between your own
  processes; it does not read model files via pickle. See
  [docs/THREAD_SAFETY.md](docs/THREAD_SAFETY.md).
* Loading a model reconstructs it via `from_config`, which re-initialises
  weights from the global RNG before the state dict is loaded
  (`docs/REPRODUCIBILITY.md`).

## Dependencies

* Runtime: `numpy>=1.24` only.
* `dev` and `build` extras are not required at runtime.

## See also

* [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md)
* [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md)
* [docs/THREAD_SAFETY.md](docs/THREAD_SAFETY.md)
* [docs/architecture.md](docs/architecture.md)
