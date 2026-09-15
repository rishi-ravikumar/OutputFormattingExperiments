pip install unsloth

echo "======================="
echo "Starting NounAtlas SRL Fine-Tuning Small"
echo "======================="


echo "======================="
echo "Mistral-Nemo-Instruct-2407"
echo "======================="

echo "======================="
echo "Inline Linear"
echo "======================="
python train_inference.py inline_linear unsloth/Mistral-Nemo-Instruct-2407 mn12_inline_linear

echo "======================="
echo "Column"
echo "======================="
python train_inference.py column unsloth/Mistral-Nemo-Instruct-2407 mn12_column

echo "======================="
echo "Standoff"
echo "======================="
python train_inference.py standoff unsloth/Mistral-Nemo-Instruct-2407 mn12_standoff

echo "======================="
echo "Inline XML"
echo "======================="
python train_inference.py inline_xml unsloth/Mistral-Nemo-Instruct-2407 mn12_inline_xml



echo "======================="
echo "Qwen2.5-14B-Instruct"
echo "======================="

echo "======================="
echo "Inline Linear"
echo "======================="
python train_inference.py inline_linear unsloth/Qwen2.5-14B-Instruct qw14_inline_linear

echo "======================="
echo "Column"
echo "======================="
python train_inference.py column unsloth/Qwen2.5-14B-Instruct qw14_column

echo "======================="
echo "Standoff"
echo "======================="
python train_inference.py standoff unsloth/Qwen2.5-14B-Instruct qw14_standoff

echo "======================="
echo "Inline XML"
echo "======================="
python train_inference.py inline_xml unsloth/Qwen2.5-14B-Instruct qw14_inline_xml


