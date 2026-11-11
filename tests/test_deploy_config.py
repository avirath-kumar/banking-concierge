"""Check that deployed images tag traces with the source commit."""

import os
import pathlib
import unittest
from string import Template
from unittest.mock import patch

from langgraph_cli.config import config_to_docker, validate_config_file
from langsmith.env import _runtime_env

CONFIG_PATH = pathlib.Path(__file__).resolve().parents[1] / "langgraph.json"


def _image_env(build_args: dict[str, str]) -> dict[str, str]:
    """Resolve the ARG and ENV lines of the generated Dockerfile for the given build args."""
    dockerfile, _ = config_to_docker(CONFIG_PATH, validate_config_file(CONFIG_PATH))
    args: dict[str, str] = {}
    env: dict[str, str] = {}
    for line in dockerfile.splitlines():
        instruction, _, rest = line.partition(" ")
        if instruction == "ARG":
            name, has_default, default = rest.partition("=")
            args[name] = build_args.get(name, default if has_default else "")
        elif instruction == "ENV":
            name, _, value = rest.partition("=")
            env[name] = Template(value).safe_substitute(args)
    return env


def _trace_metadata(env: dict[str, str]) -> dict:
    """Return the LangSmith run metadata derived from the given environment."""
    _runtime_env.get_langchain_env_var_metadata.cache_clear()
    try:
        with patch.dict(os.environ, env, clear=True):
            with patch.object(_runtime_env, "_get_default_revision_id", return_value=None):
                return _runtime_env.get_langchain_env_var_metadata()
    finally:
        _runtime_env.get_langchain_env_var_metadata.cache_clear()


class DeployRevisionTests(unittest.TestCase):
    def test_supplied_git_sha_becomes_trace_revision_id(self) -> None:
        sha = "0123456789abcdef0123456789abcdef01234567"

        env = _image_env({"GIT_SHA": sha})

        self.assertEqual(env["LANGCHAIN_REVISION_ID"], sha)
        self.assertEqual(_trace_metadata(env)["revision_id"], sha)

    def test_build_without_git_sha_sets_no_revision_id(self) -> None:
        env = _image_env({})

        self.assertEqual(env["LANGCHAIN_REVISION_ID"], "")
        self.assertNotIn("revision_id", _trace_metadata(env))

    def test_deployment_environment_overrides_image_revision(self) -> None:
        sha = "fedcba9876543210fedcba9876543210fedcba98"
        env = {**_image_env({}), "LANGCHAIN_REVISION_ID": sha}

        self.assertEqual(_trace_metadata(env)["revision_id"], sha)


if __name__ == "__main__":
    unittest.main()
