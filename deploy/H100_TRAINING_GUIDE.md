# H100 80 GB Training Guide: 350M Graph-Bound Writer + Graph-JEPA Encoder C

This guide covers renting an H100 80 GB SXM/PCIe instance on RunPod or Vast.ai, syncing the repository, running `deploy/h100_train_350m.py`, recovering from spot preemption, exporting `writer_350m_cq3.rbcq`, and shutting down the pod immediately so zero money is wasted.

## 1. Rent the H100 80 GB Pod

### RunPod
1. Go to **Pods -> Deploy**.
2. Select **H100 80GB SXM** (or **H100 PCIe**). Spot/Interruptible is fine because `h100_train_350m.py` saves atomic checkpoints.
3. Container Image: `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` (or any PyTorch 2.4+ CUDA 12.x image).
4. **Container Disk**: `40 GB` (minimum). **Volume Disk**: `0 GB` (not needed if you download the final `.rbcq` before terminating).
5. Enable **SSH** and deploy. Copy the SSH command (`ssh root@<IP> -p <PORT> -i ~/.ssh/id_ed25519`).

### Vast.ai
1. Filter for **1x H100 SXM / PCIe (80 GB VRAM)**, CUDA 12.4+, >= 10 Gbps upload/download.
2. Image: `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel`.
3. Disk space: `40 GB`.
4. Launch in **SSH** mode and copy the SSH host and port.

## 2. Upload and Sync Code + Data

From your local machine, sync the repository (excluding `.git`, large caches, and old checkpoints) to `/workspace/rebar` on the pod:

```bash
rsync -avz --progress \
  -e "ssh -p <PORT> -i ~/.ssh/id_ed25519" \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude '.pytest_cache' \
  --exclude 'models/writer_350m' \
  /home/eclipse/Documents/GitHub/rebar/ \
  root@<IP>:/workspace/rebar/
```

Verify the GPU, disk space, and Python environment on the pod:

```bash
ssh -p <PORT> -i ~/.ssh/id_ed25519 root@<IP>
nvidia-smi
df -h /workspace
cd /workspace/rebar
```

## 3. Start Training in `tmux`

Always run inside `tmux` so an SSH disconnect never kills your run:

```bash
tmux new -s train350m
```

Inside `tmux`, launch the trainer:

```bash
cd /workspace/rebar
PYTHONPATH=. python3 deploy/h100_train_350m.py \
  --data-dir data/writer \
  --vocab models/writer/fixed_vocab.json \
  --out-dir models/writer_350m \
  --steps 20000 \
  --batch-size 32 \
  --grad-accum 2 \
  --lr 3e-4 \
  --save-every 500 \
  --hourly-rate 2.10 \
  --compile \
  2>&1 | tee -a models/writer_350m/train.log
```

Detach from `tmux` at any time with `Ctrl+B` then `D`. Reattach later with:

```bash
tmux attach -t train350m
```

## 4. Monitor Loss, VRAM, and Cost

Every 10 steps, the script prints a single status line:

```text
step    500/20000 | loss=1.8421 | lr=3.00e-04 |  42150 tok/s | vram=14.82GB | elapsed=1m12s | eta=46m48s | cost=$0.042 ($2.10/hr)
```

- **Loss**: Should drop steadily during the 500-step warmup and cosine decay.
- **VRAM**: Expect ~12 to 18 GB on H100 80 GB with `bfloat16` and `batch-size 32`.
- **Cost**: Tracked live against `--hourly-rate 2.10`.
- **NaN/Inf Guard**: If a batch produces non-finite loss or gradients, the script logs `[WARN]`, skips the optimizer step, and continues without corrupting weights.

To watch the log from a second SSH session:

```bash
tail -f /workspace/rebar/models/writer_350m/train.log
```

## 5. Resume After Spot Preemption

`h100_train_350m.py` writes atomic checkpoints (`tmp` file followed by `os.replace`) every `--save-every` steps, keeping the last 3 `ckpt_step_*.pt` files plus `latest.pt` (including model, optimizer, scheduler, RNG states, and step count).

If your spot instance is preempted and restarted (or if you re-sync `models/writer_350m/latest.pt` to a new pod):

1. Reattach or start `tmux new -s train350m`.
2. Run the exact same `python3 deploy/h100_train_350m.py ...` command.
3. The script automatically detects `models/writer_350m/latest.pt`, restores exact RNG/optimizer/scheduler state, skips the pre-flight check, and resumes from `step + 1`.

## 6. Export `writer_350m_cq3.rbcq` and Download

Once training finishes, export the final checkpoint to CQ3 format:

```bash
cd /workspace/rebar
PYTHONPATH=. python3 training/writer/export_rbcq.py \
  --ckpt models/writer_350m/latest.pt \
  --out models/writer_350m/writer_350m_cq3.rbcq \
  --bits 3
```

From your **local machine**, download the exported `.rbcq` (and optionally `latest.pt` / `train.log`):

```bash
rsync -avz --progress \
  -e "ssh -p <PORT> -i ~/.ssh/id_ed25519" \
  root@<IP>:/workspace/rebar/models/writer_350m/writer_350m_cq3.rbcq \
  /home/eclipse/Documents/GitHub/rebar/models/writer_350m/
```

Verify the downloaded file locally before terminating the pod:

```bash
ls -lh /home/eclipse/Documents/GitHub/rebar/models/writer_350m/writer_350m_cq3.rbcq
```

## 7. Shut Down Immediately (Zero Waste)

As soon as `writer_350m_cq3.rbcq` is verified on your local disk:

1. **RunPod**: Open **Pods**, click **Stop**, then click **Terminate** (stopping alone still bills for storage; terminating stops all charges).
2. **Vast.ai**: Open **Instances**, click **Destroy** on the instance.
3. Confirm the instance disappears from your active billing list.
