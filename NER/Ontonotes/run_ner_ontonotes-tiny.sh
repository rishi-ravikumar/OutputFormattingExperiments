pip install unsloth

echo "======================="
echo "Starting OntoNotes NER Fine-Tuning Tiny"
echo "======================="


echo "======================="
echo "Qwen2.5 3b Instruct"
echo "======================="

echo "======================="
echo "Inline Linear"
echo "======================="
python train_inference.py inline_linear unsloth/Qwen2.5-3B-Instruct qw3b_inline_linear

echo "======================="
echo "Column"
echo "======================="
python train_inference.py column unsloth/Qwen2.5-3B-Instruct qw3b_column

echo "======================="
echo "Standoff"
echo "======================="
python train_inference.py standoff unsloth/Qwen2.5-3B-Instruct qw3b_standoff

echo "======================="
echo "Inline XML"
echo "======================="
python train_inference.py inline_xml unsloth/Qwen2.5-3B-Instruct qw3b_inline_xml


echo "======================="
echo "Phi 3.5 mini Instruct"
echo "======================="

echo "======================="
echo "Inline Linear"
echo "======================="
python train_inference.py inline_linear unsloth/Phi-3.5-mini-instruct p_inline_linear

echo "======================="
echo "Column"
echo "======================="
python train_inference.py column unsloth/Phi-3.5-mini-instruct p_column

echo "======================="
echo "Standoff"
echo "======================="
python train_inference.py standoff unsloth/Phi-3.5-mini-instruct p_standoff

echo "======================="
echo "Inline XML"
echo "======================="
python train_inference.py inline_xml unsloth/Phi-3.5-mini-instruct p_inline_xml