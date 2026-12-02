import torch
from src.utils.config import Config
from src.models.unet import UNet, MultiTaskUNet
from src.models.mamba_unet import MambaUNetV2, MambaUNetV3, MultiTaskMambaUNetV2, MultiTaskMambaUNetV3
from src.utils.mtan_losses import MTANSegLoss, MTANDepthLoss, MTANNormalsLoss, MTANMultiTaskLoss
from src.utils.metrics import ConfusionMatrixMetric, DepthMetric, NormalsMetric, count_parameters

print("--- 1. Testing Config ---")
cfg = Config.load("configs/nyuv2_cloud.yaml")
print(f"Config loaded: dataset={cfg.dataset}, classes={cfg.num_classes}, HxW={cfg.img_height}x{cfg.img_width}, tasks={cfg.num_tasks}")

print("\n--- 2. Testing MultiTask Models at 288x384 ---")
x = torch.randn(2, 3, 288, 384)

# UNet MultiTask
unet_mt = MultiTaskUNet(in_channels=3, num_classes=13, base_channels=16, depth=4, num_tasks=3)
out_unet = unet_mt(x)
print(f"UNet Multi: seg={out_unet['seg'].shape}, depth={out_unet['depth'].shape}, normals={out_unet['normals'].shape}")
assert out_unet['seg'].shape == (2, 13, 288, 384)
assert out_unet['depth'].shape == (2, 1, 288, 384)
assert out_unet['normals'].shape == (2, 3, 288, 384)

# MambaUNetV2 MultiTask
mamba_v2_mt = MultiTaskMambaUNetV2(in_channels=3, num_classes=13, d_model=32, depth=4, num_tasks=3, force_fallback=True)
out_v2 = mamba_v2_mt(x)
print(f"MambaV2 Multi: seg={out_v2['seg'].shape}, depth={out_v2['depth'].shape}, normals={out_v2['normals'].shape}")
assert out_v2['seg'].shape == (2, 13, 288, 384)
assert out_v2['depth'].shape == (2, 1, 288, 384)
assert out_v2['normals'].shape == (2, 3, 288, 384)

# MambaUNetV3 MultiTask
mamba_v3_mt = MultiTaskMambaUNetV3(in_channels=3, num_classes=13, d_model=32, depth=4, num_tasks=3, force_fallback=True)
out_v3 = mamba_v3_mt(x)
print(f"MambaV3 Multi: seg={out_v3['seg'].shape}, depth={out_v3['depth'].shape}, normals={out_v3['normals'].shape}")
assert out_v3['seg'].shape == (2, 13, 288, 384)
assert out_v3['depth'].shape == (2, 1, 288, 384)
assert out_v3['normals'].shape == (2, 3, 288, 384)

print("\n--- 3. Testing 3-Task MTAN Loss and Gradients ---")
crit = MTANMultiTaskLoss(num_tasks=3, strategy='uniform')
gt_seg = torch.randint(0, 13, (2, 288, 384))
gt_depth = torch.rand(2, 1, 288, 384) + 0.1
gt_normals = torch.randn(2, 3, 288, 384)
gt_normals = torch.nn.functional.normalize(gt_normals, p=2, dim=1)

loss, task_losses = crit(out_v3['seg'], gt_seg, out_v3['depth'], gt_depth,
                         preds_normals=out_v3['normals'], targets_normals=gt_normals)
print(f"Loss: total={loss.item():.4f}, seg={task_losses[0].item():.4f}, depth={task_losses[1].item():.4f}, normals={task_losses[2].item():.4f}")
loss.backward()
print("Gradient backward pass successful!")

print("\n--- 4. Testing Metrics ---")
cm = ConfusionMatrixMetric(num_classes=13, ignore_index=255)
cm.update(torch.argmax(out_v3['seg'], dim=1), gt_seg)
print(f"mIoU: {cm.mean_iou()*100:.2f}%, oIoU: {cm.overall_iou()*100:.2f}%, PixelAcc: {cm.pixel_accuracy()*100:.2f}%")

dm = DepthMetric()
dm.update(out_v3['depth'], gt_depth)
print(f"Depth: abs_rel={dm.abs_rel():.4f}, rmse={dm.rmse():.4f}, log_rmse={dm.log_rmse():.4f}, sq_rel={dm.sq_rel():.4f}")

nm = NormalsMetric()
nm.update(out_v3['normals'], gt_normals)
print(f"Normals: mean_error={nm.mean_error():.2f} deg, median={nm.median_error():.2f} deg, <11.25={nm.within_threshold(11.25)*100:.1f}%, <30={nm.within_threshold(30)*100:.1f}%")

print("\n--- 5. Parameter Counts with cloud config (d_model=32, base_channels=64, 3 tasks) ---")
u_cloud = MultiTaskUNet(in_channels=3, num_classes=13, base_channels=64, depth=4, num_tasks=3)
v2_cloud = MultiTaskMambaUNetV2(in_channels=3, num_classes=13, d_model=32, depth=4, num_tasks=3, force_fallback=True)
v3_cloud = MultiTaskMambaUNetV3(in_channels=3, num_classes=13, d_model=32, depth=4, num_tasks=3, force_fallback=True)
print(f"UNet (Multi 3-Task):          {count_parameters(u_cloud)['total_params']:,} params")
print(f"Mamba-UNet V2 (Multi 3-Task): {count_parameters(v2_cloud)['total_params']:,} params")
print(f"Mamba-UNet V3 (Multi 3-Task): {count_parameters(v3_cloud)['total_params']:,} params")

print("\nALL VERIFICATION TESTS PASSED PERFECTLY!")
