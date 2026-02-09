# Copyright 2025 The android_world Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utilities for loading environment variables from .env files."""

import os


def suppress_grpc_console_logs() -> None:
  """让 gRPC 不往控制台打 E0000/I0000 等日志，避免刷屏。

  将 GRPC_VERBOSITY 设为 NONE、GRPC_TRACE 设为 none。
  若需保留 gRPC 日志到文件，可在 .env 中设 GRPC_VERBOSITY=ERROR，运行时用：
    python your_script.py 2>grpc.log
  """
  os.environ.setdefault('GRPC_VERBOSITY', 'NONE')
  os.environ.setdefault('GRPC_TRACE', 'none')


def load_dotenv(path: str = '.env') -> None:
    """Load key=value pairs from a .env file into os.environ.

    Only sets variables that are not already present in os.environ, so
    existing environment variables take precedence. Lines starting with #
    are ignored. Values may be quoted with single or double quotes; quotes
    are stripped.

    Args:
        path: Path to the .env file (default: '.env'). If the file does not
            exist, this function does nothing.
    """
    if not os.path.exists(path):
        return
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                try:
                    key, value = line.split('=', 1)
                    if key not in os.environ:
                        os.environ[key] = value.strip().strip('"').strip("'")
                except ValueError:
                    pass
