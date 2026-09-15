pip install unsloth

echo "======================="
echo "Starting NounAtlas SRL Fine-Tuning Freetext"
echo "======================="


echo "======================="
echo "Qwen2.5 3b Instruct"
echo "======================="

python train_inference.py freetext unsloth/Qwen2.5-3B-Instruct qw3b_freetext

echo "======================="
echo "Phi 3.5 mini Instruct"
echo "======================="

python train_inference.py freetext unsloth/Phi-3.5-mini-instruct p_freetext

echo "======================="
echo "Mistal 7B-v0.3 Instruct"
echo "======================="

python train_inference.py freetext unsloth/mistral-7b-instruct-v0.3 m7b_freetext

echo "======================="
echo "Llama3.1 8B Instruct"
echo "======================="

python train_inference.py freetext unsloth/Meta-Llama-3.1-8B-Instruct l8b_freetext

echo "======================="
echo "Mistral-Nemo-Instruct-2407"
echo "======================="

python train_inference.py freetext unsloth/Mistral-Nemo-Instruct-2407 mn12_freetext

echo "======================="
echo "Qwen2.5-14B-Instruct"
echo "======================="

python train_inference.py freetext unsloth/Qwen2.5-14B-Instruct qw14_freetext

echo "======================="
echo "Qwen2.5-32B-Instruct"
echo "======================="

python train_inference.py freetext unsloth/Qwen2.5-32B-Instruct qw32_freetext
