#!/bin/bash
#SBATCH --job-name=vit_binding
#SBATCH --array=0-9%8
#SBATCH --output=logs/vit_binding_%A_%a.out
#SBATCH --error=logs/vit_binding_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --partition=gpu-he
#SBATCH --gres=gpu:1
#SBATCH --mem=50G

MODELS=(
    vit_base_patch16_224.dino
    vit_base_patch8_224.dino
    vit_small_patch16_224.dino
    vit_small_patch8_224.dino
    vit_7b_patch16_dinov3.lvd1689m
    vit_huge_plus_patch16_dinov3.lvd1689m
    vit_giant_patch14_reg4_dinov2.lvd142m
    vit_base_patch14_reg4_dinov2.lvd142m
    vit_large_patch14_reg4_dinov2.lvd142m
    vit_small_patch14_reg4_dinov2.lvd142m
)

# ~75% depth per architecture family
LAYERS=(
    9    # vit_base_patch16_224.dino        (12 blocks)
    9    # vit_base_patch8_224.dino         (12 blocks)
    9    # vit_small_patch16_224.dino       (12 blocks)
    9    # vit_small_patch8_224.dino        (12 blocks)
    36   # vit_7b_patch16_dinov3            (48 blocks)
    30   # vit_huge_plus_patch16_dinov3     (40 blocks)
    30   # vit_giant_patch14_reg4_dinov2    (40 blocks)
    9    # vit_base_patch14_reg4_dinov2     (12 blocks)
    18   # vit_large_patch14_reg4_dinov2    (24 blocks)
    9    # vit_small_patch14_reg4_dinov2    (12 blocks)
)

# Native input resolution for each model
SIZES=(
    224  # vit_base_patch16_224.dino
    224  # vit_base_patch8_224.dino
    224  # vit_small_patch16_224.dino
    224  # vit_small_patch8_224.dino
    512  # vit_7b_patch16_dinov3
    518  # vit_huge_plus_patch16_dinov3
    518  # vit_giant_patch14_reg4_dinov2
    518  # vit_base_patch14_reg4_dinov2
    518  # vit_large_patch14_reg4_dinov2
    518  # vit_small_patch14_reg4_dinov2
)

# Patch size for each model (used for mask downsampling)
PATCH_SIZES=(
    16   # vit_base_patch16_224.dino
    8    # vit_base_patch8_224.dino
    16   # vit_small_patch16_224.dino
    8    # vit_small_patch8_224.dino
    16   # vit_7b_patch16_dinov3
    16   # vit_huge_plus_patch16_dinov3
    14   # vit_giant_patch14_reg4_dinov2
    14   # vit_base_patch14_reg4_dinov2
    14   # vit_large_patch14_reg4_dinov2
    14   # vit_small_patch14_reg4_dinov2
)

cd /oscar/scratch/szeng26/viz_cog_arena/vit-object-binding

export HF_HOME=/oscar/scratch/szeng26/.cache/huggingface
export TORCH_HOME=/oscar/scratch/szeng26/.cache/torch

MODEL=timm/${MODELS[$SLURM_ARRAY_TASK_ID]}
LAYER=${LAYERS[$SLURM_ARRAY_TASK_ID]}
SIZE=${SIZES[$SLURM_ARRAY_TASK_ID]}
PATCH=${PATCH_SIZES[$SLURM_ARRAY_TASK_ID]}

echo "Running model: $MODEL, layer: $LAYER, size: $SIZE, patch: $PATCH"

ACTIVATION_DIR="/oscar/scratch/szeng26/viz_cog_arena/vit-object-binding/data/activations/$MODEL"

python src/main.py mode=extract_and_save model.name=$MODEL \
    model.patch_size=$PATCH \
    data_extractor.image_processor.shortest_edge=$SIZE \
    "data_extractor.image_processor.crop_size=[$SIZE,$SIZE]" \
    && \
python src/main.py mode=train model.name=$MODEL trainer.layer=$LAYER \
    model.patch_size=$PATCH \
    data_extractor.image_processor.shortest_edge=$SIZE \
    "data_extractor.image_processor.crop_size=[$SIZE,$SIZE]" \
    && \
rm -rf "$ACTIVATION_DIR" && echo "Cleaned up activations: $ACTIVATION_DIR"
