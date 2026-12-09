"""AutoVLA prompt construction and action-token decoding (NOT included in this repository).

The module used in the study copied two pieces of code from AutoVLA (https://github.com/ucla-mobility/AutoVLA):
  * the chain-of-thought prompt of models/autovla.py `get_prompt` (use_cot=True, as in
    config/training/qwen2.5-vl-3B-nuplan-grpo-cot.yaml), and
  * the action-token rollout of models/action_tokenizer.py (`ActionTokenizer.rollout`).
AutoVLA's Academic Software License forbids passing the software or derivatives of it to anyone, so this file is a
placeholder. To run AutoVLA, accept that license, clone AutoVLA, and replace this file with a module that defines:

  ACTION_START_ID = 151665   id of the first <action_i> token (AutoVLA's action_start_id)
  PIXELS = 109760            the video min_pixels == max_pixels used by AutoVLA
  build_messages(scene) -> list
      The chat messages of AutoVLA's get_prompt(use_cot=True) for one line of build_inputs.py output
      (scene["images"]: 4 history-frame paths per camera key front_camera / front_left_camera /
      front_right_camera, each passed as a "video" item with min_pixels = max_pixels = PIXELS;
      scene["velocity"], scene["acceleration"]: 2-vectors whose norms fill the prompt; scene["command"]: the
      driving instruction text, lower-cased).
  class ActionDecoder(codebook_path)
      .decode(token_ids) -> (T, 3) float64 array of [x, y, heading] poses in the ego frame: drop ids below
      ACTION_START_ID, map the rest to the codebook (pickle["token_all"]["veh"], shape (n, 6, 4, 2)), and roll
      the tokens out exactly as ActionTokenizer.rollout does (one 0.5 s pose per token).

generate.py and hf_check.py import these names; everything else in cross_paradigm/scripts/autovla is our own code.
"""
raise ImportError(
    "cross_paradigm/scripts/autovla/autovla_common.py is a placeholder: AutoVLA's licence does not allow "
    "redistributing its prompt/decoder code. See the docstring of this file and README.md (AutoVLA) to build it "
    "from your own AutoVLA clone.")
