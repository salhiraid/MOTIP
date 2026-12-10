MOTIP2 scale S, 31 keypoints, ONE graph (detector + trajectory adapter + ID decoder) -- RANDOM WEIGHTS (torch.manual_seed(0)),
NOT a trained model: for testing the Orin / TensorRT toolchain only. Config configs/motip2/s_vehicles_kp.yaml.
Detector input x: (1,3,896,1184) float32 = height 896, width 1184, RGB in [0,1], no mean/std normalisation.
Other inputs/outputs, dynamic axes, operators: export_meta.json and docs/DEPLOY_ORIN.md (section 3a).
Trained export (same resolution):
  python tools/export_onnx.py --config configs/motip2/s_vehicles_kp.yaml --ckpt outputs/s_vehicles_kp/checkpoint_9.pth --out-dir export/orin/s --height 896 --width 1184 --format single --verify
Verified with onnxruntime only (selected id_logits vs two-graph pipeline 3.1e-06). No TensorRT engine was built.
