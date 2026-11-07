import unittest

from compiler.examples.qwen3_int8.run import chat_template_token_ids, QwenInt8Error


class Encoding:
    def __init__(self, ids):
        self.ids = ids


class Tokenizer:
    def __init__(self, output):
        self.output = output

    def apply_chat_template(self, *args, **kwargs):
        return self.output


class EncodingCompatibilityTests(unittest.TestCase):
    def test_single_rust_encoding_keeps_exact_chatml_ids(self):
        ids = [151644, 872, 198, 108386, 151645]
        for result in (Encoding(ids), [Encoding(ids)], {"input_ids": [Encoding(ids)]}, ids, [ids]):
            self.assertEqual(chat_template_token_ids(Tokenizer(result), [], enable_thinking=False), ids)

    def test_multiple_encodings_cannot_be_silently_concatenated(self):
        with self.assertRaises(QwenInt8Error):
            chat_template_token_ids(Tokenizer([Encoding([1]), Encoding([2])]), [], enable_thinking=False)


if __name__ == "__main__":
    unittest.main()
