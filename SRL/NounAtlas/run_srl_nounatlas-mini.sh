pip install unsloth

echo "======================="
echo "Starting NounAtlas SRL Fine-Tuning Mini"
echo "======================="


echo "======================="
echo "Mistal 7B-v0.3 Instruct"
echo "======================="

echo "======================="
echo "Inline Linear"
echo "======================="
python train_inference.py inline_linear unsloth/mistral-7b-instruct-v0.3 m7b_inline_linear

echo "======================="
echo "Column"
echo "======================="
python train_inference.py column unsloth/mistral-7b-instruct-v0.3 m7b_column

echo "======================="
echo "Standoff"
echo "======================="
python train_inference.py standoff unsloth/mistral-7b-instruct-v0.3 m7b_standoff

echo "======================="
echo "Inline XML"
echo "======================="
python train_inference.py inline_xml unsloth/mistral-7b-instruct-v0.3 m7b_inline_xml



echo "======================="
echo "Llama3.1 8B Instruct"
echo "======================="

echo "======================="
echo "Inline Linear"
echo "======================="
python train_inference.py inline_linear unsloth/Meta-Llama-3.1-8B-Instruct l8b_inline_linear

echo "======================="
echo "Column"
echo "======================="
python train_inference.py column unsloth/Meta-Llama-3.1-8B-Instruct l8b_column

echo "======================="
echo "Standoff"
echo "======================="
python train_inference.py standoff unsloth/Meta-Llama-3.1-8B-Instruct l8b_standoff

echo "======================="
echo "Inline XML"
echo "======================="
python train_inference.py inline_xml unsloth/Meta-Llama-3.1-8B-Instruct l8b_inline_xml