# Learned geometry: VGGT

Extract the `learned_geometry/` folder into the existing project root. The scripts do not change SfM or COLMAP files. Install in a separate Python environment if dependency versions conflict:

```bash
pip install -r learned_geometry/requirements.txt
python learned_geometry/run_vggt.py --prepare-only
python learned_geometry/run_vggt.py --device cuda --new-count 10
python learned_geometry/compare_poses.py
```

The first command requires Internet; VGGT weights (`facebook/VGGT-1B`, research checkpoint) are downloaded on the first inference. Use local inference, not an external demo, for patient data. CPU is supported by the script but can be very slow and memory intensive; CUDA recommended. For a memory smoke test: `--new-count 3 --old f_0064962.png --width 392 --height 294` (replace the filename with your designated old image). For the full set: `--new-count 0`. Never merge independently predicted batches without aligning their coordinate frames. By default selects the first ten sorted new images and all old images. Use `--new-start N` for another contiguous group or `--new name1.png name2.png ...` to select explicitly. Choose based on overlap with the designated old image and coverage of the reference; report the selection, and compare the same inputs where feasible. `--output results/learned_geometry/vggt_trial2` separates runs. Pass `--vggt results/learned_geometry/vggt_trial2/poses.json` to compare that run.

## Method

- Read the actual Kannala-Brandt intrinsics from `calib.yaml` (OpenCV fisheye polynomial with four coefficients), rectify to a virtual centered pinhole of horizontal FOV 100 degrees, keeping the optical coordinate frame. Export rectified images and virtual K in `input.json`; `--prepare-only` permits visual inspection before inference. The virtual projection may crop some peripheral content. Network input is RGB [0,1] and both image dimensions are multiples of 14. Black/invalid pixels are excluded from exported points, not treated as a learned segmentation mask.
- VGGT jointly predicts camera extrinsics/intrinsics and depth; no SfM poses or BA are supplied. Predicted intrinsics are distinct from the known virtual intrinsics; the cloud is unprojected using the predicted K, consistent with the network output. Confidence filtering is percentile-based, not a proof of geometric correctness. The network assumes a coherent scene; tissue deformation may bias results. All input cameras receive predictions, not necessarily reliable localizations.
- Output `poses.json` follows the existing SfM convention (T_cw and T_wc); `reconstruction.npz` stores depth, confidence, K, poses, points and colors. `points3D.ply` is the joint cloud; `points3D_new.ply` is the subset from new images (still predicted jointly with old images). `metrics.json` contains timing, point counts and CUDA peak allocated memory. Scale arbitrary.
- `compare_poses.py` discovers previous SfM `poses.json` files and COLMAP `colmap/results/txt/images.txt`. Export COLMAP TXT first if needed. Sim(3) is fitted using only shared new camera centers (at least three non-collinear); old poses are excluded from the fit. Results: position disagreement in reference arbitrary units, normalized by RMS radius of shared reference camera centers; rotation disagreement in degrees. New residual is alignment diagnostic, old residual is comparison not ground-truth error. Nearly collinear centers can give unstable alignment. Different reference subsets/scales and dense vs sparse point counts are not directly equivalent. Report coverage and alignment quality. No meaningful common reprojection RMSE is provided by this script: it would require independent shared 2D tracks, not simply reprojecting VGGT's own depth.

References: https://github.com/facebookresearch/vggt ; https://arxiv.org/abs/2503.11651 . The network weights and real EndoMapper inputs were not available during script validation.
