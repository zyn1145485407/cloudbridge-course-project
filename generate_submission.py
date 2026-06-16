from cloudbridge.agent import CustomerServiceAgent
from cloudbridge.config import ProjectPaths
from cloudbridge.rag import KnowledgeBase


def main() -> None:
    paths = ProjectPaths.discover()
    paths.outputs_dir.mkdir(parents=True, exist_ok=True)
    kb = KnowledgeBase.from_zip(paths.knowledge_zip)
    agent = CustomerServiceAgent(kb)
    out_path = paths.outputs_dir / "submission_platform.csv"
    agent.write_submission(paths.question_csv, out_path)
    legacy_path = paths.outputs_dir / "submission.csv"
    agent.write_submission(paths.question_csv, legacy_path)
    print(f"已生成平台提交文件：{out_path}")


if __name__ == "__main__":
    main()
