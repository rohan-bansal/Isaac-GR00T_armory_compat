# Isaac GR00T N1.7 — Armory compatibility branch

This branch is a slim checkout of NVIDIA's
[Isaac GR00T N1.7 release](https://github.com/NVIDIA/Isaac-GR00T/tree/n1.7-release)
for use by [Armory](https://github.com/rohan-bansal/armory).

It preserves the N1.7 inference source used by Armory while:

- supporting Armory's Python 3.11 environment;
- delegating runtime dependency versions to Armory's `uv.lock`;
- supporting Hugging Face checkpoints stored in repository subfolders;
- omitting training examples, demo data, deployment wheels, evaluation code, and nested
  benchmark submodules that Armory does not use.

The branch is based on NVIDIA commit
[`23ace64f`](https://github.com/NVIDIA/Isaac-GR00T/commit/23ace64f17aa5015259b8609d371eb61a357c776).
Armory pins an exact commit of this branch through a Git submodule.

For standalone training, evaluation, documentation, and NVIDIA's supported installation
instructions, use the upstream repository instead.

## License

The retained NVIDIA source is licensed under Apache-2.0. See [LICENSE](LICENSE) and
[ATTRIBUTIONS.md](ATTRIBUTIONS.md).
