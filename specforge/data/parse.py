import importlib
import json
import re
import warnings
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import PreTrainedTokenizer

from .template import ChatTemplate

__all__ = [
    "GeneralParser",
    "GLMParser",
    "HarmonyParser",
    "KimiK3Parser",
    "ThinkingParser",
]


class Parser(ABC):

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: ChatTemplate,
    ):
        self.tokenizer = tokenizer
        self.chat_template = chat_template
        self.standard_keys = {"role", "content", "tool_calls"}

    @abstractmethod
    def parse(
        self, conversation: "Conversation", max_length: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parse the conversation into a list of tensors.

        Args:
            conversation: The conversation to parse.

        Returns:
            A list of tensors: [input_ids, loss_mask]
        """

    def _sanitize_message(self, message: dict) -> dict:
        """
        Clean up individual messages, handling the following issues:
        1. `tool_calls` is a string → Parse as a list
        2. `tool_calls[].function.arguments` is a string → Parse as a dictionary
        3. Non-standard fields (extra, etc.) in `tool_calls[]` → Remove
        """
        cleaned = {k: v for k, v in message.items() if k in self.standard_keys}

        # ===== handle tool_calls =====
        if "tool_calls" in cleaned:
            tool_calls = cleaned["tool_calls"]

            # tool_calls is a string → Parsing
            if isinstance(tool_calls, str):
                try:
                    tool_calls = json.loads(tool_calls)
                except json.JSONDecodeError:
                    warnings.warn(
                        f"Failed to parse tool_calls JSON string, removing tool_calls"
                    )
                    cleaned.pop("tool_calls", None)
                    return cleaned

            # Clean each tool_call
            if isinstance(tool_calls, list):
                sanitized_tool_calls = []

                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue

                    # Only retain the standard fields: id, type, function
                    clean_tc = {
                        "id": tc.get("id", ""),
                        "type": tc.get("type", "function"),
                    }

                    # handle function
                    func = tc.get("function", {})
                    if isinstance(func, dict):
                        clean_func = {
                            "name": func.get("name", ""),
                        }

                        arguments = func.get("arguments", {})
                        if isinstance(arguments, str):
                            try:
                                arguments = json.loads(arguments)
                            except json.JSONDecodeError:
                                warnings.warn(
                                    f"Failed to parse arguments for tool '{clean_func['name']}': "
                                    f"{arguments[:100]}..."
                                )
                                arguments = {}

                        clean_func["arguments"] = arguments
                        clean_tc["function"] = clean_func

                    sanitized_tool_calls.append(clean_tc)

                cleaned["tool_calls"] = sanitized_tool_calls

        return cleaned

    def _normalize_message(self, message: dict) -> dict:
        role = message.get("role", message.get("from", ""))
        content = message.get("content") or message.get("value") or ""

        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant"):
            role = "assistant"

        normalized = {**message, "role": role, "content": content}
        normalized.pop("from", None)
        normalized.pop("value", None)
        return normalized


_harmony_encoding = None


class GeneralParser(Parser):

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: ChatTemplate,
    ):
        super().__init__(tokenizer, chat_template)
        self.system_prompt = chat_template.system_prompt
        self.user_message_separator = f"{chat_template.end_of_turn_token}"
        self.assistant_message_separator = f"{chat_template.assistant_header}"
        self.set_assistant_pattern(chat_template)

    def apply_chat_template(self, messages, tool, **kwargs) -> str:
        conversation = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            tools=tool if tool else None,
            **kwargs,
        )
        return conversation

    def set_assistant_pattern(self, chat_template: ChatTemplate):
        if chat_template.assistant_pattern_type == "longcat":
            self.assistant_pattern = (
                re.escape(self.assistant_message_separator)
                + r"([\s\S]*?(?:"
                + re.escape("[Round ")
                + r"\d+"
                + re.escape("] USER:")
                + "|$))"
            )
        elif chat_template.assistant_pattern_type == "inkling":
            terminators = "|".join(
                re.escape(token)
                for token in (
                    "<|message_user|>",
                    "<|message_tool|>",
                    "<|message_system|>",
                )
            )
            self.assistant_pattern = (
                re.escape(self.assistant_message_separator)
                + r"([\s\S]*?(?:"
                + terminators
                + "|$))"
            )
        elif chat_template.assistant_pattern_type == "glm":
            self.assistant_pattern = (
                re.escape(self.assistant_message_separator)
                + r"(?:</think>)?"
                + r"([\s\S]*?(?:"
                + re.escape(self.chat_template.end_of_turn_token)
                + "|$))"
            )
        else:
            self.assistant_pattern = (
                re.escape(self.assistant_message_separator)
                + r"([\s\S]*?(?:"
                + re.escape(self.chat_template.end_of_turn_token)
                + "|$))"
            )

    def parse(
        self,
        conversation: "Conversation",
        max_length: int,
        preformatted: bool = False,
        train_only_last_turn: bool = False,
        tool: List[Dict] = [],
        **kwargs,
    ) -> Dict[str, List[torch.Tensor]]:
        if not preformatted:
            conversation = [
                self._normalize_message(message) for message in conversation
            ]
            messages = []

            if conversation[0]["role"] == "system":
                warnings.warn(
                    f"The first message is from system, we will use the system prompt from the data and ignore the system prompt from the template"
                )
                messages.append(
                    {"role": "system", "content": conversation[0]["content"]}
                )
                conversation = conversation[1:]
            else:
                if self.system_prompt:
                    messages.append({"role": "system", "content": self.system_prompt})

            while conversation and conversation[0]["role"] != "user":
                warnings.warn(
                    f"Dropping leading '{conversation[0]['role']}' message before the first user turn."
                )
                conversation = conversation[1:]

            for j, sentence in enumerate(conversation):
                role = sentence["role"]
                if j == 0:
                    if role != "user":
                        warnings.warn(
                            f"Conversation must start with a 'user' role, but found '{role}'. Conversation truncated."
                        )
                        break
                else:
                    prev_role = conversation[j - 1]["role"]
                    if role == "tool" and prev_role not in ["assistant", "tool"]:
                        warnings.warn(
                            f"A 'tool' message must follow an 'assistant' or 'tool' message, but was preceded by '{prev_role}'. Conversation truncated."
                        )
                        break
                    if role == "assistant" and prev_role not in ["user", "tool"]:
                        warnings.warn(
                            f"An 'assistant' message must follow a 'user' or 'tool' message, but was preceded by '{prev_role}'. Conversation truncated."
                        )
                        break
                sentence = self._sanitize_message(sentence)
                messages.append(sentence)
            try:
                conversation = self.apply_chat_template(messages, tool=tool, **kwargs)
            except (ValueError, TypeError):
                # Fallback rendering for tokenizers without built-in chat_template
                warnings.warn(
                    "Tokenizer does not have a chat_template, using fallback rendering."
                )
                parts = []
                bos_token = getattr(self.tokenizer, "bos_token", None)
                user_header = self.chat_template.user_header or ""
                assistant_header = self.chat_template.assistant_header or ""
                end_of_turn = self.chat_template.end_of_turn_token or ""

                # Add BOS token at the start
                if bos_token:
                    parts.append(bos_token)

                for msg in messages:
                    if msg["role"] == "system":
                        parts.append(msg["content"])
                    elif msg["role"] == "user":
                        parts.append(f"{user_header}{msg['content']}")
                    elif msg["role"] == "assistant":
                        parts.append(f"{assistant_header}{msg['content']}{end_of_turn}")
                conversation = "".join(parts)

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.unk_token_id

        # get input_ids
        encoding = self.tokenizer(
            conversation,
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=False,
        )
        input_ids = encoding.input_ids[0]
        loss_mask = torch.zeros(len(input_ids), dtype=torch.long)

        matches = list(re.finditer(self.assistant_pattern, conversation, re.DOTALL))
        if train_only_last_turn and matches:
            matches = [matches[-1]]  # Only keep the last match

        for match in matches:
            content_start_char = match.start(1)
            content_end_char = match.end(1)

            # --- Core Alternative Operation: Calculate Token Index Based on Prefix String Length ---
            # Encode the text "assistant start", the length of which is the position of the starting token.
            prefix_ids = self.tokenizer.encode(
                conversation[:content_start_char],
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
            )
            # Encodes the text "assistant end", the length of which is the position of the end token.
            full_ids = self.tokenizer.encode(
                conversation[:content_end_char],
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
            )

            start_token_idx = len(prefix_ids)
            end_token_idx = len(full_ids)

            # Handling out-of-bounds errors caused by truncation
            actual_start = min(start_token_idx, len(input_ids))
            actual_end = min(end_token_idx, len(input_ids))

            if actual_start < actual_end:
                loss_mask[actual_start:actual_end] = 1

        # Zero out loss_mask for ignore_tokens
        ignore_tokens = self.chat_template.ignore_token
        if ignore_tokens:
            for token_str in ignore_tokens:
                start = 0
                while True:
                    idx = conversation.find(token_str, start)
                    if idx == -1:
                        break
                    ignore_start_char = idx
                    ignore_end_char = idx + len(token_str)

                    prefix_ids = self.tokenizer.encode(
                        conversation[:ignore_start_char],
                        add_special_tokens=False,
                        truncation=True,
                        max_length=max_length,
                    )
                    full_ids = self.tokenizer.encode(
                        conversation[:ignore_end_char],
                        add_special_tokens=False,
                        truncation=True,
                        max_length=max_length,
                    )

                    start_token_idx = min(len(prefix_ids), len(input_ids))
                    end_token_idx = min(len(full_ids), len(input_ids))

                    if start_token_idx < end_token_idx:
                        loss_mask[start_token_idx:end_token_idx] = 0

                    start = ignore_end_char

        return input_ids, loss_mask


class HarmonyParser(Parser):
    def __init__(self, tokenizer: PreTrainedTokenizer, chat_template: ChatTemplate):
        super().__init__(tokenizer, chat_template)
        self.reasoning_levels = ["low", "medium", "high"]
        self.default_reasoning_level = "low"

    def build_single_turn_prompt(
        self,
        prompt_text: str,
        role: str,
        content: str,
    ) -> str:
        """Embed user message into the required prompt template."""
        if role == "system":
            prompt_text = f"<|start|>system<|message|>{content}<|end|>"
        elif role == "assistant_reasoning_effort":
            prompt_text = f"<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: 2025-06-28\n\nReasoning: {content.lower()}\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
        elif role == "user":
            prompt_text += f"<|start|>user<|message|>{content}<|end|>"
        elif role == "assistant_analysis":
            prompt_text += (
                f"<|start|>assistant<|channel|>analysis<|message|>{content}<|end|>"
            )
        elif role == "assistant_commentary":
            prompt_text += (
                f"<|start|>assistant<|channel|>commentary<|message|>{content}<|end|>"
            )
        elif role == "assistant_final":
            prompt_text += (
                f"<|start|>assistant<|channel|>final<|message|>{content}<|end|>"
            )
        else:
            raise ValueError(f"Unknown role: {role}")
        return prompt_text

    def parse(
        self,
        conversation: "Conversation",
        max_length: int,
        preformatted: bool = False,
        train_only_last_turn: bool = False,
        tool: List[Dict] = [],
    ) -> List[torch.Tensor]:
        if not preformatted:
            prompt_text = ""
            for j, message in enumerate(conversation):
                if j == 0 and (
                    message["role"] != "system"
                    and message["role"] != "assistant_reasoning_effort"
                ):
                    prompt_text = self.build_single_turn_prompt(
                        prompt_text,
                        "assistant_reasoning_effort",
                        self.default_reasoning_level,
                    )
                prompt_text = self.build_single_turn_prompt(
                    prompt_text, message["role"], message["content"]
                )
            conversation = prompt_text

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.unk_token_id

        encoding = self.tokenizer(
            conversation,
            return_offsets_mapping=True,
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=False,
        )
        input_ids = encoding.input_ids[0]
        offsets = encoding.offset_mapping[0]
        loss_mask = torch.zeros(len(input_ids), dtype=torch.long)

        # Find spans of assistant responses using regex
        # We match `<|start|>assistant` and only extract the content following it.
        # This continues until `<|start|>user<|message|>` appears, or until the end of the string.
        pattern = re.compile(
            r"<\|start\|>assistant([\s\S]*?)(?=<\|start\|>user<\|message\|>|$)"
        )

        # Find all matching segments
        matches = list(pattern.finditer(conversation))
        if train_only_last_turn and matches:
            matches = [matches[-1]]  # Only keep the last match

        for match in matches:
            # match.start(0) is the start index of the full match (including `<|start|>assistant`)
            # match.start(1) is the start index of the first capture group (excluding `<|start|>assistant`)
            # match.end(1) is the end index of the content
            start_char = match.start(1)
            end_char = match.end(1)

            # Map character indices to token indices
            for idx, (ts, te) in enumerate(offsets):
                # Set mask to 1 only if the token's character range falls entirely within the "content area"
                if ts >= start_char and te <= end_char:
                    loss_mask[idx] = 1

        return input_ids, loss_mask


class ThinkingParser(GeneralParser):
    """
    Parser for thinking/reasoning models.

    This parser processes the entire conversation (not just the last turn).
    It handles reasoning_content and tool_calls in assistant messages.
    The loss mask covers from assistant_header to end_of_turn_token (inclusive).
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: ChatTemplate,
    ):
        super().__init__(tokenizer, chat_template)
        self.standard_keys = {
            "role",
            "content",
            "tool_calls",
            "reasoning_content",
            "name",
            "tool_call_id",
        }

    def apply_chat_template(self, messages, tool, **kwargs) -> str:
        """Apply chat template to all messages, handling reasoning_content and tool_calls."""
        # See GeneralParser.apply_chat_template: pass `None` rather than an empty
        # list so templates don't enter tool-use mode when there are no tools.
        conversation = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            add_special_tokens=False,
            tools=tool if tool else None,
            **kwargs,
        )
        return conversation

    def parse(
        self,
        conversation: "Conversation",
        max_length: int,
        preformatted: bool = False,
        train_only_last_turn: bool = False,
        tool: List[Dict] = [],
        **kwargs,
    ) -> Dict[str, List[torch.Tensor]]:
        """Parse conversation, processing all assistant turns for loss mask."""
        if self.chat_template.enable_thinking:
            kwargs["enable_thinking"] = True
        return super().parse(
            conversation, max_length, preformatted, train_only_last_turn, tool, **kwargs
        )


class KimiK3Parser(Parser):
    """Tokenize Kimi-K3 XTML without flattening its encoding segments.

    Kimi-K3's Python chat renderer assigns ``allow_special`` per segment.
    Re-encoding the rendered string would turn special-looking user text into
    structural tokens, so both token IDs and the assistant loss mask are
    derived from the tokenizer's native ``build_chat_segments`` representation.
    """

    _OPEN_TOKEN = "<|open|>"
    _CLOSE_TOKEN = "<|close|>"
    _SEP_TOKEN = "<|sep|>"
    _END_OF_MSG_TOKEN = "<|end_of_msg|>"
    _RENDER_KWARGS = {
        "image_prompts",
        "response_format",
        "response_schema",
        "thinking",
        "thinking_effort",
        "tool_choice",
    }

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: ChatTemplate,
    ):
        super().__init__(tokenizer, chat_template)

    @staticmethod
    def _maybe_load_json(value: Any) -> Any:
        if not isinstance(value, str) or not value:
            return value
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value

    @staticmethod
    def _load_json_container(value: Any, field: str) -> Any:
        if not isinstance(value, str):
            return value
        try:
            return json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"Kimi-K3 {field} must contain valid JSON") from error

    @staticmethod
    def _normalize_thinking(value: Any) -> bool:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized == "true":
                return True
            if normalized == "false":
                return False
            raise ValueError(
                "Kimi-K3 'thinking' must be a boolean or one of 'true'/'false'"
            )
        return bool(value)

    def _prepare_messages(self, conversation: "Conversation") -> List[Dict[str, Any]]:
        if not isinstance(conversation, list) or not conversation:
            raise ValueError("Kimi-K3 conversation must be a non-empty list")

        messages = []
        for index, message in enumerate(conversation):
            if not isinstance(message, dict):
                raise TypeError(f"Kimi-K3 message {index} must be a dictionary")

            role = message.get("role", message.get("from", ""))
            if role in ("human", "user"):
                role = "user"
            elif role in ("gpt", "assistant"):
                role = "assistant"
            elif role == "developer":
                # Match SGLang's OpenAI request normalization for Kimi-K3.
                role = "system"

            if role not in {"system", "user", "assistant", "tool"}:
                raise ValueError(f"Unsupported Kimi-K3 message role: {role!r}")

            if "content" in message:
                content = message["content"]
            else:
                content = message.get("value", "")
            if content is None:
                content = ""

            normalized = {
                key: value
                for key, value in message.items()
                if value not in (None, "")
            }
            normalized.pop("from", None)
            normalized.pop("value", None)
            normalized["role"] = role
            normalized["content"] = content

            for field in ("tool_calls", "tools"):
                if field in normalized:
                    parsed = self._load_json_container(normalized[field], field)
                    if parsed in (None, [], {}):
                        normalized.pop(field)
                    else:
                        normalized[field] = parsed
            messages.append(normalized)

        return messages

    def _prepare_tools(self, tools: Any) -> Optional[List[Dict[str, Any]]]:
        if tools in (None, "", []):
            return None
        tools = self._load_json_container(tools, "tools")
        if isinstance(tools, dict):
            tools = [tools]
        if not isinstance(tools, list):
            raise TypeError("Kimi-K3 tools must be a list or dictionary")
        return tools or None

    def _prepare_render_kwargs(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        render_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key in self._RENDER_KWARGS and value not in (None, "")
        }

        legacy_thinking = kwargs.get("enable_thinking")
        thinking = render_kwargs.get("thinking")
        if thinking is None:
            thinking = (
                self.chat_template.enable_thinking
                if legacy_thinking is None
                else legacy_thinking
            )
        render_kwargs["thinking"] = self._normalize_thinking(thinking)

        for key in (
            "image_prompts",
            "response_format",
            "response_schema",
            "thinking_effort",
            "tool_choice",
        ):
            if key in render_kwargs:
                render_kwargs[key] = self._maybe_load_json(render_kwargs[key])

        # Kimi-K3's tokenizer applies this default before build_chat_segments.
        # Supplying it explicitly keeps the segment and native-token paths equal.
        render_kwargs.setdefault("thinking_effort", "max")
        return render_kwargs

    def _get_segment_builder(self):
        builder = getattr(self.tokenizer, "build_chat_segments", None)
        if callable(builder):
            return builder

        tokenizer_module = importlib.import_module(self.tokenizer.__class__.__module__)
        builder = getattr(tokenizer_module, "build_chat_segments", None)
        if not callable(builder):
            raise TypeError(
                "Kimi-K3 tokenizer must expose build_chat_segments in its "
                "tokenization module"
            )
        return builder

    @staticmethod
    def _normalize_token_ids(encoded: Any) -> List[int]:
        if hasattr(encoded, "input_ids"):
            encoded = encoded.input_ids
        elif isinstance(encoded, dict):
            encoded = encoded["input_ids"]

        if isinstance(encoded, torch.Tensor):
            encoded = encoded.detach().cpu().tolist()
        if encoded and isinstance(encoded[0], list):
            if len(encoded) != 1:
                raise ValueError("Kimi-K3 parser expects one conversation at a time")
            encoded = encoded[0]
        return [int(token_id) for token_id in encoded]

    @staticmethod
    def _is_assistant_message_header(header: str) -> bool:
        return header.startswith("message") and bool(
            re.search(r'(?:^|\s)role="assistant"(?:\s|$)', header)
        )

    def _encode_segments_with_turn_ids(
        self, segments: List[Any]
    ) -> Tuple[List[int], List[int], int]:
        encode_segments = getattr(self.tokenizer, "_encode_chat_segments", None)
        if not callable(encode_segments):
            raise TypeError("Kimi-K3 tokenizer must expose _encode_chat_segments")

        token_ids: List[int] = []
        token_turn_ids: List[int] = []
        active_turn: Optional[int] = None
        turn_count = 0
        tag_control: Optional[str] = None
        tag_parts: List[str] = []
        awaiting_assistant_end = False

        for segment in segments:
            text = str(segment.text)
            allow_special = bool(segment.allow_special)
            segment_ids = self._normalize_token_ids(encode_segments([segment]))
            token_ids.extend(segment_ids)
            token_turn_ids.extend(
                [active_turn if active_turn is not None else -1] * len(segment_ids)
            )

            if allow_special and text in (self._OPEN_TOKEN, self._CLOSE_TOKEN):
                tag_control = text
                tag_parts = []
                continue

            if tag_control is not None:
                if allow_special and text == self._SEP_TOKEN:
                    header = "".join(tag_parts).strip()
                    if (
                        tag_control == self._OPEN_TOKEN
                        and self._is_assistant_message_header(header)
                    ):
                        if active_turn is not None:
                            raise ValueError("Nested Kimi-K3 assistant messages")
                        active_turn = turn_count
                        turn_count += 1
                    elif (
                        tag_control == self._CLOSE_TOKEN
                        and header == "message"
                        and active_turn is not None
                    ):
                        awaiting_assistant_end = True
                    tag_control = None
                    tag_parts = []
                else:
                    tag_parts.append(text)
                continue

            if (
                allow_special
                and text == self._END_OF_MSG_TOKEN
                and active_turn is not None
            ):
                if not awaiting_assistant_end:
                    raise ValueError(
                        "Kimi-K3 assistant message ended without a close tag"
                    )
                active_turn = None
                awaiting_assistant_end = False

        if active_turn is not None:
            raise ValueError("Unterminated Kimi-K3 assistant message")
        return token_ids, token_turn_ids, turn_count

    def parse(
        self,
        conversation: "Conversation",
        max_length: int,
        preformatted: bool = False,
        train_only_last_turn: bool = False,
        tool: Optional[List[Dict]] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if preformatted:
            raise ValueError(
                "Kimi-K3 preformatted strings cannot preserve allow_special "
                "segment metadata; pass structured messages instead"
            )
        if max_length is not None and max_length < 0:
            raise ValueError("max_length must be non-negative")

        messages = self._prepare_messages(conversation)
        tools = self._prepare_tools(tool)
        render_kwargs = self._prepare_render_kwargs(kwargs)

        segment_builder = self._get_segment_builder()
        segments = segment_builder(
            messages,
            tools=tools,
            add_generation_prompt=False,
            **render_kwargs,
        )
        segment_ids, token_turn_ids, turn_count = self._encode_segments_with_turn_ids(
            segments
        )

        native_ids = self._normalize_token_ids(
            self.tokenizer.apply_chat_template(
                messages,
                tools=tools,
                tokenize=True,
                add_generation_prompt=False,
                return_dict=False,
                **render_kwargs,
            )
        )
        if segment_ids != native_ids:
            raise RuntimeError(
                "Kimi-K3 segment encoding does not match "
                "apply_chat_template(tokenize=True)"
            )

        if max_length is not None:
            native_ids = native_ids[:max_length]
            token_turn_ids = token_turn_ids[:max_length]

        input_ids = torch.tensor(native_ids, dtype=torch.long)
        if train_only_last_turn and turn_count:
            selected_turn = turn_count - 1
            loss_mask = torch.tensor(
                [int(turn_id == selected_turn) for turn_id in token_turn_ids],
                dtype=torch.long,
            )
        else:
            loss_mask = torch.tensor(
                [int(turn_id >= 0) for turn_id in token_turn_ids],
                dtype=torch.long,
            )
        return input_ids, loss_mask


class GLMParser(GeneralParser):
    """Render GLM-5.2's hybrid-thinking template consistently for training."""

    def apply_chat_template(self, messages, tool, **kwargs) -> str:
        kwargs.setdefault("enable_thinking", False)
        return super().apply_chat_template(messages, tool, **kwargs)
