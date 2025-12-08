from typing import TYPE_CHECKING

import torch
import numpy as np

if TYPE_CHECKING:
    from .model import Model


@torch.no_grad()
def generate(prompt: str,
             model: "Model",
             max_new_tokens: int = 24,
             gradually: bool = True,
             device: str | None = None) -> str:
    """
    Generates a sequence of tokens (mathematical expression) based on a given prompt.

    Args:
        prompt (str): The initial text prompt to start generation from.
        model (Model): The model used for generating the sequence.
        max_new_tokens (int, optional): The maximum number of new tokens to generate. Defaults to 24.
        gradually (bool, optional): If True, prints tokens as they are generated and returns an empty string.
                                    If False, returns the complete decoded string at the end.
                                    Defaults to True.
        device (str | None, optional): The device (e.g., 'cpu' or 'cuda') on which to run the model. Defaults to None.

    Returns:
        str: The decoded generated string if `gradually` is False.
             An empty string if `gradually` is True (as tokens are printed directly).
    """

    model.eval()

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    device = torch.device(device)

    model = model.to(device)

    tokenizer = model.t
    context_size = model.context_size

    ids, isn, mants, exps = tokenizer.encode(prompt)

    while len(ids) < context_size:
        ids.insert(0, tokenizer.PAD_ID)
        isn.insert(0, 0)
        mants.insert(0, 0.0)
        exps.insert(0, -100)
    if len(ids) > context_size:
        ids = ids[-context_size:]
        isn = isn[-context_size:]
        mants = mants[-context_size:]
        exps = exps[-context_size:]

    qf = model.qf.detach().cpu().numpy()

    generated_ids = []
    generated_isn = []
    generated_mants = []
    generated_exps = []

    for step in range(max_new_tokens):
        ids_t = torch.tensor([ids], dtype=torch.long, device=device)
        isn_t = torch.tensor([isn], dtype=torch.long, device=device)
        mants_t = torch.tensor([mants], dtype=torch.float, device=device)
        exps_t = torch.tensor([exps], dtype=torch.long, device=device)

        with torch.no_grad():
            out = model(ids_t, isn_t, mants_t, exps_t)

        sel_logits = out['sel_logits'][0, -1] # [2]
        tok_logits = out['tok_logits'][0, -1] # [V_text]
        exp_logits = out['exp_logits'][0, -1] # [V_exp]
        f_pred_val = float(out['f_pred'][0, -1].item())

        sel_pred = int(torch.argmax(sel_logits).item()) # 0=text, 1=number

        if sel_pred == 0:
            # text
            next_id = int(torch.argmax(tok_logits).item())
            next_isn = 0
            next_mant = 0.0
            next_exp = -100

        else:
            # numeric
            next_exp = int(torch.argmax(exp_logits).item())
            next_isn = 1

            idx = int(np.argmin(np.abs(qf - f_pred_val)))
            mant_val = float(qf[idx])
            next_mant = float(round(mant_val, 3))

            next_id = tokenizer.NUM_ID

        generated_ids.append(int(next_id))
        generated_isn.append(int(next_isn))
        generated_mants.append(float(next_mant))
        generated_exps.append(int(next_exp))

        ids.pop(0)
        isn.pop(0)
        mants.pop(0)
        exps.pop(0)
        ids.append(next_id)
        isn.append(next_isn)
        mants.append(next_mant)
        exps.append(next_exp)

        token_str = tokenizer.decode([int(next_id)],
                                     [int(next_isn)],
                                     [float(next_mant)],
                                     [int(next_exp)])
        if gradually:
            print(token_str, end=' ')

        if next_isn == 0 and next_id == tokenizer.EOS_ID:
            break

    result = tokenizer.decode(generated_ids, generated_isn, generated_mants, generated_exps)

    return result if gradually == False else ''