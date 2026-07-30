import json
import os
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import Dataset

from specforge.data.preprocessing import (
    build_eagle3_dataset,
    preprocess_conversations,
)
from specforge.data.template import TEMPLATE_REGISTRY
from specforge.utils import safe_conversations_generator


@dataclass(frozen=True)
class EncodeSegment:
    text: str
    allow_special: bool = False


class SegmentAwareKimiK3Tokenizer:
    pad_token_id = 0
    unk_token_id = 0
    special_ids = {
        "<|open|>": 101,
        "<|close|>": 102,
        "<|sep|>": 103,
        "<|end_of_msg|>": 104,
    }

    def __init__(self):
        self.last_messages = None
        self.last_tools = None
        self.last_kwargs = None

    @staticmethod
    def _text(text):
        text = str(text)
        return [EncodeSegment(text)] if text else []

    @staticmethod
    def _control(text):
        return [EncodeSegment(text, allow_special=True)]

    @classmethod
    def _open(cls, tag, attrs=()):
        segments = cls._control("<|open|>") + cls._text(tag)
        for key, value in attrs:
            segments += cls._text(f' {key}="{value}"')
        return segments + cls._control("<|sep|>")

    @classmethod
    def _close(cls, tag):
        return (
            cls._control("<|close|>")
            + cls._text(tag)
            + cls._control("<|sep|>")
        )

    @classmethod
    def _message(cls, role, body, attrs=()):
        return (
            cls._open("message", [("role", role), *attrs])
            + body
            + cls._close("message")
            + cls._control("<|end_of_msg|>")
        )

    def build_chat_segments(
        self,
        messages,
        tools=None,
        add_generation_prompt=True,
        thinking=True,
        **kwargs,
    ):
        segments = []
        if tools:
            segments += self._message(
                "system",
                self._text("# Tools\n" + json.dumps(tools, sort_keys=True)),
                [("type", "tool-declare")],
            )

        if thinking and kwargs.get("thinking_effort"):
            segments += self._message(
                "system",
                self._text(f"thinking_effort={kwargs['thinking_effort']}"),
                [("type", "thinking-effort")],
            )

        for message in messages:
            role = message["role"]
            if role == "system" and message.get("tools"):
                segments += self._message(
                    "system",
                    self._text(
                        "dynamic-tools="
                        + json.dumps(message["tools"], sort_keys=True)
                    ),
                    [("type", "tool-declare")],
                )
                continue

            attrs = []
            if message.get("name"):
                attrs.append(("name", message["name"]))
            body = []
            if role == "assistant":
                if thinking:
                    body += self._open("think")
                    body += self._text(
                        message.get("reasoning_content")
                        or message.get("reasoning")
                        or ""
                    )
                    body += self._close("think")
                body += self._open("response")
                body += self._text(message.get("content") or "")
                body += self._close("response")
                if message.get("tool_calls"):
                    body += self._open("tools")
                    body += self._text(json.dumps(message["tool_calls"]))
                    body += self._close("tools")
            else:
                body += self._text(message.get("content") or "")
            segments += self._message(role, body, attrs)

        if kwargs.get("tool_choice"):
            segments += self._message(
                "system",
                self._text(f"tool_choice={kwargs['tool_choice']}"),
                [("type", "tool-choice")],
            )
        if kwargs.get("response_format"):
            segments += self._message(
                "system",
                self._text(
                    "response_format="
                    + json.dumps(kwargs["response_format"], sort_keys=True)
                ),
                [("type", "response-format")],
            )
        if add_generation_prompt:
            segments += self._open("message", [("role", "assistant")])
        return segments

    def _encode_text_piece(self, text, allow_special_tokens=False):
        if allow_special_tokens and text in self.special_ids:
            return [self.special_ids[text]]
        return [2000 + ord(char) for char in text]

    def _encode_chat_segments(self, segments):
        token_ids = []
        for segment in segments:
            token_ids.extend(
                self._encode_text_piece(
                    segment.text,
                    allow_special_tokens=segment.allow_special,
                )
            )
        return token_ids

    def apply_chat_template(
        self,
        messages,
        tools=None,
        tokenize=False,
        add_generation_prompt=True,
        return_dict=False,
        **kwargs,
    ):
        kwargs.setdefault("thinking_effort", "max")
        self.last_messages = messages
        self.last_tools = tools
        self.last_kwargs = dict(kwargs)
        segments = self.build_chat_segments(
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        if tokenize:
            return self._encode_chat_segments(segments)
        return "".join(segment.text for segment in segments)

    def decode(self, token_ids):
        inverse_special = {value: key for key, value in self.special_ids.items()}
        return "".join(
            inverse_special[token_id]
            if token_id in inverse_special
            else chr(token_id - 2000)
            for token_id in token_ids
        )


class TestKimiK3Parser(unittest.TestCase):
    def setUp(self):
        self.tokenizer = SegmentAwareKimiK3Tokenizer()
        self.template = TEMPLATE_REGISTRY.get("kimi-k3")

    def _preprocess(self, conversation, **kwargs):
        return preprocess_conversations(
            self.tokenizer,
            [conversation],
            self.template,
            max_length=4096,
            tools=[kwargs.pop("tools", [])],
            **{key: [value] for key, value in kwargs.items()},
        )

    @staticmethod
    def _row(result, key):
        return result[key][0][0]

    def test_uses_native_segment_tokenization_for_special_looking_user_text(self):
        conversation = [
            {
                "role": "user",
                "content": "literal <|open|> and <|end_of_msg|>",
            },
            {"role": "assistant", "content": "answer"},
        ]
        result = self._preprocess(conversation)
        input_ids = self._row(result, "input_ids").tolist()

        expected = self.tokenizer.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=False,
            thinking=True,
            thinking_effort="max",
        )
        self.assertEqual(expected, input_ids)
        expected_open_tokens = sum(
            segment.allow_special and segment.text == "<|open|>"
            for segment in self.tokenizer.build_chat_segments(
                conversation,
                add_generation_prompt=False,
                thinking=True,
                thinking_effort="max",
            )
        )
        self.assertEqual(
            expected_open_tokens,
            input_ids.count(self.tokenizer.special_ids["<|open|>"]),
        )

    def test_named_assistant_and_last_turn_mask(self):
        conversation = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "name": "analysis", "content": "first"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "name": "final", "content": "second"},
        ]
        result = self._preprocess(conversation, thinking=False)
        all_mask = self._row(result, "loss_mask")
        self.assertGreater(int(all_mask.sum()), 0)

        last_result = preprocess_conversations(
            self.tokenizer,
            [conversation],
            TEMPLATE_REGISTRY.get("kimi-k3-instruct"),
            max_length=4096,
            train_only_last_turn=True,
            tools=[[]],
        )
        input_ids = self._row(last_result, "input_ids")
        last_mask = self._row(last_result, "loss_mask")
        masked_text = self.tokenizer.decode(input_ids[last_mask.bool()].tolist())
        self.assertIn("second", masked_text)
        self.assertNotIn("first", masked_text)
        self.assertNotIn('role="assistant" name="final"', masked_text)
        self.assertTrue(masked_text.endswith("<|end_of_msg|>"))

    def test_preserves_dynamic_tools_and_malformed_argument_text(self):
        malformed_arguments = '{"city":'
        conversation = [
            {
                "role": "system",
                "content": "",
                "tools": [{"name": "dynamic_lookup"}],
            },
            {"role": "user", "content": "weather"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": malformed_arguments,
                        },
                    }
                ],
            },
        ]
        result = self._preprocess(conversation)
        input_ids = self._row(result, "input_ids")
        rendered = self.tokenizer.decode(input_ids.tolist())
        self.assertIn("dynamic-tools=", rendered)
        self.assertEqual(
            malformed_arguments,
            self.tokenizer.last_messages[2]["tool_calls"][0]["function"][
                "arguments"
            ],
        )

    def test_preserves_unknown_fields_and_drops_empty_containers(self):
        conversation = [
            {
                "role": "user",
                "content": "q",
                "future_kimi_field": "keep-me",
            },
            {
                "role": "assistant",
                "content": "answer",
                "tool_calls": [],
            },
        ]
        self._preprocess(conversation)
        self.assertEqual(
            "keep-me", self.tokenizer.last_messages[0]["future_kimi_field"]
        )
        self.assertNotIn("tool_calls", self.tokenizer.last_messages[1])

    def test_forwards_controls_without_none_overriding_defaults(self):
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "object"},
            },
        }
        conversation = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "{}"},
        ]
        self._preprocess(
            conversation,
            tool_choice="required",
            response_format=json.dumps(response_format),
        )
        self.assertEqual("max", self.tokenizer.last_kwargs["thinking_effort"])
        self.assertEqual("required", self.tokenizer.last_kwargs["tool_choice"])
        self.assertEqual(
            response_format, self.tokenizer.last_kwargs["response_format"]
        )
        self.assertNotIn("response_schema", self.tokenizer.last_kwargs)

    def test_rejects_preformatted_text_without_segment_metadata(self):
        with self.assertRaisesRegex(ValueError, "segment metadata"):
            preprocess_conversations(
                self.tokenizer,
                ["already rendered"],
                self.template,
                max_length=128,
                is_preformatted=True,
                tools=[[]],
            )

    def test_safe_generator_has_stable_schema_for_mixed_controls(self):
        rows = [
            {
                "conversations": [
                    {"role": "user", "content": "q1"},
                    {"role": "assistant", "content": "a1"},
                ]
            },
            {
                "conversations": [
                    {"role": "user", "content": "q2"},
                    {"role": "assistant", "content": "a2"},
                ],
                "thinking": False,
                "response_format": {"type": "json_object"},
                "tools": [{"type": "function", "function": {"name": "lookup"}}],
            },
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "mixed.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            dataset = Dataset.from_generator(
                generator=safe_conversations_generator,
                gen_kwargs={"file_path": str(path)},
                cache_dir=temp_dir,
                keep_in_memory=True,
            )

        self.assertEqual(2, len(dataset))
        self.assertEqual(
            {"conversations", "tools", "chat_template_kwargs"},
            set(dataset.column_names),
        )
        self.assertEqual({}, json.loads(dataset[0]["chat_template_kwargs"]))
        self.assertFalse(
            json.loads(dataset[1]["chat_template_kwargs"])["thinking"]
        )

    def test_safe_generator_stabilizes_message_keys_across_writer_batches(self):
        plain_row = {
            "conversations": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
            ]
        }
        rows = [plain_row for _ in range(1001)]
        rows.append(
            {
                "conversations": [
                    {
                        "role": "system",
                        "content": "",
                        "tools": [{"name": "dynamic_lookup"}],
                    },
                    {"role": "user", "content": "weather"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "arguments": '{"city":',
                                },
                            }
                        ],
                    },
                ]
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "message-schema.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            dataset = Dataset.from_generator(
                generator=safe_conversations_generator,
                gen_kwargs={"file_path": str(path)},
                cache_dir=temp_dir,
                keep_in_memory=True,
            )

        self.assertEqual(1002, len(dataset))
        self.assertEqual(
            {"content", "role", "tool_calls", "tools"},
            set(dataset.features["conversations"].feature),
        )
        self.assertEqual(
            [{"name": "dynamic_lookup"}],
            json.loads(dataset[-1]["conversations"][0]["tools"]),
        )
        self.assertEqual(
            '{"city":',
            json.loads(dataset[-1]["conversations"][2]["tool_calls"])[0][
                "function"
            ]["arguments"],
        )


@unittest.skipUnless(
    os.environ.get("SPECFORGE_KIMI_K3_TOKENIZER"),
    "set SPECFORGE_KIMI_K3_TOKENIZER for real tokenizer parity",
)
class TestRealKimiK3Tokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        cls.tokenizer = AutoTokenizer.from_pretrained(
            os.environ["SPECFORGE_KIMI_K3_TOKENIZER"],
            trust_remote_code=True,
        )

    def test_real_tokenizer_parity_and_mask_edges(self):
        conversation = [
            {
                "role": "system",
                "content": "",
                "tools": [{"name": "dynamic_lookup"}],
            },
            {
                "role": "user",
                "content": "literal <|open|> and <|end_of_msg|>",
            },
            {
                "role": "assistant",
                "name": "final",
                "reasoning_content": "reason",
                "content": "answer",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"city":',
                        },
                    }
                ],
            },
        ]
        result = preprocess_conversations(
            self.tokenizer,
            [conversation],
            TEMPLATE_REGISTRY.get("kimi-k3"),
            max_length=4096,
            tools=[[]],
        )
        input_ids = result["input_ids"][0][0]
        loss_mask = result["loss_mask"][0][0]
        expected = self.tokenizer.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=False,
            thinking=True,
            thinking_effort="max",
        )
        self.assertEqual(expected, input_ids.tolist())
        self.assertGreater(int(loss_mask.sum()), 0)

    def test_real_safe_generator_to_eagle3_dataset(self):
        rows = [
            {
                "conversations": [
                    {"role": "user", "content": "literal <|open|>"},
                    {"role": "assistant", "content": "answer"},
                ]
            },
            {
                "conversations": [
                    {
                        "role": "system",
                        "content": "",
                        "tools": [{"name": "dynamic_lookup"}],
                    },
                    {"role": "user", "content": "weather"},
                    {
                        "role": "assistant",
                        "name": "final",
                        "content": "answer",
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "arguments": '{"city":',
                                },
                            }
                        ],
                    },
                ],
                "thinking": False,
                "response_format": {"type": "json_object"},
            },
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "real-e2e.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            dataset = Dataset.from_generator(
                generator=safe_conversations_generator,
                gen_kwargs={"file_path": str(path)},
                cache_dir=temp_dir,
                keep_in_memory=True,
            )
            processed = build_eagle3_dataset(
                dataset,
                self.tokenizer,
                chat_template="kimi-k3",
                max_length=4096,
                shuffle_seed=0,
                num_proc=1,
            )

        self.assertEqual(2, len(processed))
        self.assertEqual(
            {"attention_mask", "input_ids", "loss_mask"},
            set(processed.column_names),
        )
        self.assertTrue(
            all(int(loss_mask.sum().item()) > 0 for loss_mask in processed["loss_mask"])
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
