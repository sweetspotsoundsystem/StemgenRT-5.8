# Joint teacher training for three streaming specialists

The experiment starts with the four-checkpoint Bass average and the released Drums and Vocals specialists. Two copies of all three spectral output heads train on the same crops. Each update scores ordinary Drums, Bass, Vocals and physical Other, plus one isolated or absent Bass example. Both arms update the three heads through the residual Other error. Their streaming states and sample alignment match those of the starting models.

The reference arm learns from the recorded stems. In the distilled arm each ordinary loss averages its recorded-stem error and its offline-teacher error. The pinned CPU HDemucs teacher supplies Drums, Bass and Vocals on the registered stereo crop. Its fourth target is reconstructed from the physical mixture and those three estimates. Both arms use recorded references for the isolated and absent conditions. The teacher runs only while fitting.

Run `scripts/train_joint_teacher.py fit` with the registered JSON plan, its SHA-256, output directory and fit device. Supply the same plan and output directory to the `score` and `report` stages. The stages authenticate the inputs and save the paired Adam state after each completed update. Only the final raw heads enter the artist comparison. The plan identifies the original model files, teacher checkpoint, audio manifest, aligned crop addresses, training schedule, runtime and numerical criteria.

The independent model exporter accepts `--joint-teacher-heads CHECKPOINT SHA256 ARM` after construction of the registered four-checkpoint Bass average. The arm names are `reference` and `distilled`. The resulting streaming graphs use the existing three specialists and exact residual Other.
