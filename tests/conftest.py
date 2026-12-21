import os
import tempfile
from pathlib import Path

import pytest

os.environ["VOICEMEMO_HOME"] = tempfile.mkdtemp(prefix="voicememo-test-")  # 测试不碰真正的 ~/.voicememo


@pytest.fixture
def sample_docx() -> bytes:
    """2026-11-30 实测从听悟导出的原文 docx（29 秒的测试录音）。"""
    return (Path(__file__).parent / "fixtures" / "tingwu-sample.docx").read_bytes()
