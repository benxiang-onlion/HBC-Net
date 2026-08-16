# Security policy

Report security or privacy issues privately to the repository maintainers rather than in a public issue. Relevant concerns include leaked credentials, path traversal in file tools, unsafe checkpoint loading, malicious serialized PyTorch objects, and accidental inclusion of patient information.

PyTorch checkpoints may execute code when loaded through unsafe serialization paths. Inspect provenance and prefer weights-only loading where supported. This repository does not automatically download or execute third-party checkpoints.
