pip install unsloth

echo "======================="
echo "Starting OntoNotes NER Fine-Tuning Tuple"
echo "======================="


echo "======================="
echo "Qwen2.5 3b Instruct"
echo "======================="

python train_inference.py tuple unsloth/Qwen2.5-3B-Instruct qw3b_tuple

echo "======================="
echo "Phi 3.5 mini Instruct"
echo "======================="

python train_inference.py tuple unsloth/Phi-3.5-mini-instruct p_tuple

echo "======================="
echo "Mistal 7B-v0.3 Instruct"
echo "======================="

python train_inference.py tuple unsloth/mistral-7b-instruct-v0.3 m7b_tuple

echo "======================="
echo "Llama3.1 8B Instruct"
echo "======================="

python train_inference.py tuple unsloth/Meta-Llama-3.1-8B-Instruct l8b_tuple

echo "======================="
echo "Mistral-Nemo-Instruct-2407"
echo "======================="

python train_inference.py tuple unsloth/Mistral-Nemo-Instruct-2407 mn12_tuple

echo "======================="
echo "Qwen2.5-14B-Instruct"
echo "======================="

python train_inference.py tuple unsloth/Qwen2.5-14B-Instruct qw14_tuple

echo "======================="
echo "Qwen2.5-32B-Instruct"
echo "======================="

python train_inference.py tuple unsloth/Qwen2.5-32B-Instruct qw32_tuple
