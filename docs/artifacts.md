# Benchmark artifact bundle

The full per-question answers, per-dataset metrics, tree statistics, tree archives, and frozen manifests are stored outside Git. The local consolidated bundle is at the ignored `results/final/logs/` path. Google Drive upload is pending because the rclone OAuth sign-in app reached its rate limit; no benchmark is being rerun or rescored for this transfer.

The bundle mirrors the repository layout under `results/final/logs/`. It includes the saved answer JSONL files, metric CSVs, tree-stat CSVs, tree ZIPs, resolved config, and manifests. The repository retains compact result tables and SHA-256 provenance in `results/run_registry.json`.

- **Drive destination:** `RAPTOR_Lab03_Final_Benchmark_Artifacts_2026-12-10`
- **Folder URL:** not created yet.
- **Access:** no Drive folder has been created or shared; sharing permissions have not been changed.

Raw source dataset payloads are not part of the bundle. The tree exports and prediction logs contain derived text from benchmark sources; check the source dataset terms before sharing the folder beyond the project.
