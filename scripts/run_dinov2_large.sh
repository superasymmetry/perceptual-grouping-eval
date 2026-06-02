export HF_HOME=/oscar/scratch/szeng26/.cache/huggingface
export TORCH_HOME=/oscar/scratch/szeng26/.cache/torch
#!/bin/bash
#SBATCH --job-name=dinov2_large_probe
#SBATCH --output=logs/dinov2_large_%j.out
#SBATCH --error=logs/dinov2_large_%j.err
#SBATCH --time=10:00:00
#SBATCH --partition=gpu-he
#SBATCH --gres=gpu:1
#SBATCH --mem=70G

cd /oscar/scratch/szeng26/viz_cog_arena/vit-object-binding

python src/main.py mode=extract_and_save model.name=facebook/dinov2-large
python src/main.py mode=train model.name=facebook/dinov2-large trainer.layer=18
