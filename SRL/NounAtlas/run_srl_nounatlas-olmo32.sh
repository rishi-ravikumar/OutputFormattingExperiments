pip install unsloth

echo "======================="
echo "Starting NounAtlas SRL Fine-Tuning OLMo-32B"
echo "======================="

echo "======================="
echo "OLMo-32B-Instruct"
echo "======================="

echo "======================="
echo "Inline Linear"
echo "======================="
python train_inference.py inline_linear unsloth/OLMo-2-0325-32B-Instruct ol32_inline_linear

echo "======================="
echo "Column"
echo "======================="
python train_inference.py column unsloth/OLMo-2-0325-32B-Instruct ol32_column

echo "======================="
echo "Standoff"
echo "======================="
python train_inference.py standoff unsloth/OLMo-2-0325-32B-Instruct ol32_standoff

echo "======================="
echo "Inline XML"
echo "======================="
python train_inference.py inline_xml unsloth/OLMo-2-0325-32B-Instruct ol32_inline_xml

echo "======================="
echo "Freetext"
echo "======================="

python train_inference.py freetext unsloth/OLMo-2-0325-32B-Instruct ol32_freetext