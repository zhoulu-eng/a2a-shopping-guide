import os
import json
from typing import Any, Dict, Optional
from datetime import datetime


class ArtifactStore:
    """
    ArtifactStore

    负责：
    1. 将 Agent 输出持久化到本地文件系统
    2. 支持按 task_id 分类存储
    3. 支持 JSON / Markdown 两种格式
    4. 用于 A2A trace / debug / replay

    这是 Agent 系统“可观测性”的核心组件
    """

    def __init__(self, base_path: str = "artifacts"):
        self.base_path = base_path
        os.makedirs(self.base_path, exist_ok=True)

    def _task_dir(self, task_id: str) -> str:
        path = os.path.join(self.base_path, task_id)
        os.makedirs(path, exist_ok=True)
        return path

    def save_json(
        self,
        task_id: str,
        name: str,
        data: Dict[str, Any],
    ) -> str:
        """
        保存 JSON artifact
        """
        task_dir = self._task_dir(task_id)
        file_path = os.path.join(task_dir, f"{name}.json")

        payload = {
            "task_id": task_id,
            "name": name,
            "timestamp": datetime.utcnow().isoformat(),
            "data": data,
        }

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        return file_path

    def save_text(
        self,
        task_id: str,
        name: str,
        text: str,
        suffix: str = ".md",
    ) -> str:
        """
        保存文本 artifact（如 final_answer.md）
        """
        task_dir = self._task_dir(task_id)
        file_path = os.path.join(task_dir, f"{name}{suffix}")

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(text)

        return file_path

    def load_json(
        self,
        task_id: str,
        name: str,
    ) -> Optional[Dict[str, Any]]:
        """
        读取 JSON artifact
        """
        file_path = os.path.join(self.base_path, task_id, f"{name}.json")

        if not os.path.exists(file_path):
            return None

        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def list_task_artifacts(self, task_id: str) -> Dict[str, str]:
        """
        列出某个 task 的所有 artifact 文件
        """
        task_dir = self._task_dir(task_id)

        files = {}
        for f in os.listdir(task_dir):
            files[f] = os.path.join(task_dir, f)

        return files