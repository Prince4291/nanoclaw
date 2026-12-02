"""
技能加载器模块

用于发现和加载 Agent 技能文件。
"""

import os
from pathlib import Path
from typing import Optional

import yaml

class SkillsLoader:
    """
    技能加载器。

    扫描技能目录，解析 SKILL.md 文件的 frontmatter，
    提供技能摘要和详细内容加载功能。
    """

    SKILL_FILE_NAME = "SKILL.md"

    def __init__(self, skills_dir: str = "skills"):
        """
        初始化技能加载器。

        Args:
            skills_dir: 技能目录路径，默认为 "skills"
        """
        self.skills_dir = skills_dir

    def _parse_frontmatter(self, content: str) -> tuple[dict, str]:
        """
        解析 SKILL.md 文件内容的 frontmatter。

        Args:
            content: SKILL.md 文件的完整内容

        Returns:
            元组 (metadata字典, 去掉frontmatter后的正文)
            如果没有 frontmatter，返回 (空字典, 原文)
        """
        frontmatter_start = "---\n"

        # 检查是否以 frontmatter 开头
        if not content.startswith(frontmatter_start):
            return {}, content

        # 查找第二个 "---"
        second_delimiter_pos = content.find("\n---", len(frontmatter_start))
        if second_delimiter_pos == -1:
            # 没有找到结束标记，返回原内容
            return {}, content

        # 提取 YAML 内容
        yaml_content = content[len(frontmatter_start):second_delimiter_pos]

        try:
            metadata = yaml.safe_load(yaml_content)
            if metadata is None:
                metadata = {}
        except yaml.YAMLError:
            metadata = {}

        # 提取正文（跳过结束标记和换行）
        body_start = second_delimiter_pos + len("\n---")
        if body_start < len(content) and content[body_start] == "\n":
            body_start += 1
        body = content[body_start:]

        return metadata, body

    def build_skills_summary(self) -> str:
        """
        构建技能摘要字符串。

        Returns:
            格式化的技能摘要字符串，如果没有技能则返回空字符串
        """
        skills_path = Path(self.skills_dir)

        # 检查技能目录是否存在
        if not skills_path.exists():
            return ""

        discovered_skills = []

        # 遍历子目录查找 SKILL.md
        for skill_dir in skills_path.iterdir():
            if not skill_dir.is_dir():
                continue

            skill_file = skill_dir / self.SKILL_FILE_NAME
            if not skill_file.exists():
                continue

            try:
                content = skill_file.read_text(encoding="utf-8")
                metadata, _ = self._parse_frontmatter(content)

                name = metadata.get("name", skill_dir.name)
                description = metadata.get("description", "无描述")

                # 计算相对路径
                relative_path = f"{self.skills_dir}/{skill_dir.name}"

                discovered_skills.append({
                    "name": name,
                    "description": description,
                    "path": f"{relative_path}/{self.SKILL_FILE_NAME}"
                })
            except Exception:
                # 跳过无法解析的文件
                continue

        # 如果没有找到任何技能，返回空字符串
        if not discovered_skills:
            return ""

        # 构建摘要字符串
        intro = "你有以下技能可用。当你需要使用某项技能时，请先用 read_file 工具读取对应的 SKILL.md 文件获取详细指南。\n\n可用技能：\n"

        skill_lines = []
        for skill in discovered_skills:
            skill_lines.append(f"- {skill['name']} ({skill['path']}): {skill['description']}")

        return intro + "\n".join(skill_lines)

    def load_skill(self, name: str) -> Optional[str]:
        """
        加载指定技能的内容。

        Args:
            name: 技能名称（子目录名）

        Returns:
            技能正文内容，如果找不到则返回 None
        """
        skill_file = Path(self.skills_dir) / name / self.SKILL_FILE_NAME

        if not skill_file.exists():
            return None

        try:
            content = skill_file.read_text(encoding="utf-8")
            _, body = self._parse_frontmatter(content)
            return body
        except Exception:
            return None

    def list_skills(self) -> list[dict]:
        """
        列出所有已发现的技能。

        Returns:
            技能列表，每个元素为包含 name, description, path 的字典
        """
        skills_path = Path(self.skills_dir)

        # 检查技能目录是否存在
        if not skills_path.exists():
            return []

        discovered_skills = []

        # 遍历子目录查找 SKILL.md
        for skill_dir in skills_path.iterdir():
            if not skill_dir.is_dir():
                continue

            skill_file = skill_dir / self.SKILL_FILE_NAME
            if not skill_file.exists():
                continue

            try:
                content = skill_file.read_text(encoding="utf-8")
                metadata, _ = self._parse_frontmatter(content)

                skill_name = metadata.get("name", skill_dir.name)
                description = metadata.get("description", "无描述")

                # 计算相对路径
                relative_path = f"{self.skills_dir}/{skill_dir.name}"

                discovered_skills.append({
                    "name": skill_name,
                    "description": description,
                    "path": f"{relative_path}/{self.SKILL_FILE_NAME}"
                })
            except Exception:
                # 跳过无法解析的文件
                continue

        return discovered_skills