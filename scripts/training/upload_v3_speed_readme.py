from huggingface_hub import HfApi, login
import os

token = os.getenv("HUGGING_FACE_HUB_TOKEN") or os.getenv("HF_TOKEN")
if token:
    login(token=token)

api = HfApi()
repo_id = "satoyutaka/Qwen2.5-7B-AgentBench-llm2025_advance_v3-speed"

readme_path = "/Users/yutako/AgentBench-comp/experiments/exp_20260224_035423/v3_speed_readme.md"

api.upload_file(
    path_or_fileobj=readme_path,
    path_in_repo="README.md",
    repo_id=repo_id,
    commit_message="Add V3-speed model card (Seven Falls, Eight Rises edition)"
)

print(f"✅ README.md uploaded to https://huggingface.co/{repo_id}")
