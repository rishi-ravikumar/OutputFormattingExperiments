pip install unsloth

echo "======================="
echo "Starting PHEE ED Fine-Tuning Medium"
echo "======================="

echo "======================="
echo "Qwen2.5-32B-Instruct"
echo "======================="

echo "======================="
echo "Inline Linear"
echo "======================="
python train_inference_batch.py inline_linear unsloth/Qwen2.5-32B-Instruct qw32_inline_linear

echo "======================="
echo "Column"
echo "======================="
python train_inference_batch.py column unsloth/Qwen2.5-32B-Instruct qw32_column

echo "======================="
echo "Standoff"
echo "======================="
python train_inference_batch.py standoff unsloth/Qwen2.5-32B-Instruct qw32_standoff

echo "======================="
echo "Inline XML"
echo "======================="
python train_inference_batch.py inline_xml unsloth/Qwen2.5-32B-Instruct qw32_inline_xml