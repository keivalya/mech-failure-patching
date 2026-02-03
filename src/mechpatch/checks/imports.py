from __future__ import annotations


def main() -> None:
    import mechpatch.config
    import mechpatch.envs.libero
    import mechpatch.envs.libero_runner
    import mechpatch.models.openvla
    import mechpatch.models.openvla_hf
    import mechpatch.run.baseline
    import mechpatch.run.rollout
    import mechpatch.utils.factory
    import mechpatch.utils.logging
    import mechpatch.utils.reporting
    import mechpatch.utils.seed

    print("Imports OK")


if __name__ == "__main__":
    main()
