from opencompass.configs.datasets.ARC_e.ARC_e_gen_1e0de5 import ARC_e_datasets
from opencompass.configs.datasets.hellaswag.hellaswag_gen_6faab5 import hellaswag_datasets
from opencompass.models import HuggingFacewithChatTemplate


class PatchedQwenChatModel(HuggingFacewithChatTemplate):
    """Compatibility shim for Qwen2Tokenizer in the Week5 OpenCompass env."""

    def _load_tokenizer(self, *args, **kwargs):
        super()._load_tokenizer(*args, **kwargs)
        if not hasattr(self.tokenizer, "batch_encode_plus"):
            self.tokenizer.batch_encode_plus = self.tokenizer.__call__


datasets = [*ARC_e_datasets, *hellaswag_datasets]

models = [
    dict(
        type=PatchedQwenChatModel,
        abbr="qwen2.5-7b-instruct-local-hf-chat-gen",
        path="/nfs100/xiaoyixiao/models/Qwen2.5-7B-Instruct",
        tokenizer_path="/nfs100/xiaoyixiao/models/Qwen2.5-7B-Instruct",
        max_seq_len=4096,
        max_out_len=4,
        batch_size=64,
        model_kwargs=dict(torch_dtype="auto", trust_remote_code=True),
        tokenizer_kwargs=dict(trust_remote_code=True),
        run_cfg=dict(num_gpus=1),
    )
]

work_dir = "results/raw/formal_qwen25_7b_opencompass_arc_hellaswag_gen_chat"
