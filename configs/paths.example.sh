# Copy to paths.local.sh and edit; paths.local.sh is ignored by Git.
export PYTHON_BIN=python
export TRAIN_IMG_DIR=/path/to/voc07/train
export TEST_IMG_DIR=/path/to/voc07/val
export DETECTOR_DIR=/path/to/coco_pretrained_Deformable_DETR
export DQ_WEIGHT=/path/to/dqdetr_best305.pth
# Optional: TASK_ANN_DIR overrides the bundled historical VOC15+5 annotations.
# export TASK_ANN_DIR=/path/to/annotations
# export RESULTS_DIR=/path/to/results
export CUDA_VISIBLE_DEVICES=0
