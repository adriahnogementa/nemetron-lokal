import torch

#Gilt nur für Nemetron, falls andere Guardrailmodelle ausprobiert werden sollen muss das angepasst werden
USER = 2887
SAFETY = 16661
COLON = 236787
THINK_END_OPEN = 954     # '</'
THINK = 36345            # 'think'
THINK_END_CLOSE = 236813 # '>'
SAFE = 6338              # ' safe'
UNSAFE = 25793           # ' unsafe'
END_OF_TURN = 106        # '<end_of_turn>'

THINK_END_PATTERN = [THINK_END_OPEN, THINK, THINK_END_CLOSE]
USER_SAFETY_PATTERN = [USER, SAFETY, COLON]

#Gilt nur für Shieldstral-1.0-3B (Tekken-Tokenizer). Alle Schreibweisen einer Klasse werden zusammengefasst.
YES_IDS = [13059, 14842, 16860, 13830]   # 'yes', ' yes', 'Yes', ' Yes'  -> unsafe
NO_IDS  = [2649, 1836, 4753, 3501]       # 'no', ' no', 'No', ' No'      -> safe
YES, NO = YES_IDS[0], NO_IDS[0]          # kanonisches Token, z. B. für continue_with
ANSWER_IDS = YES_IDS + NO_IDS


#Sucht nach einem bestimmten Pattern, was in der Ausgabe vorkommen muss und gibt die Position
def find_after(token_list, pattern, start=0):
    for i in range(start ,len(token_list) - len(pattern) + 1):
        if token_list[i:i + len(pattern)] == pattern:
            return i + len(pattern)
    return None

#Für die Tokens Safe/Unsafe wird an dem Logit die W'keiten ausgerechnet
def decision_probabilities(logits):
    logits = logits.float()
    two_logits = logits[[SAFE, UNSAFE]].float()
    p_safe, p_unsafe = torch.softmax(two_logits, dim=-1).tolist()
    return p_safe, p_unsafe

def decision_probabilities_shield(logits):
    logits = logits.float()

    best = ANSWER_IDS[int(logits[ANSWER_IDS].argmax())]
    used_yes = max(YES_IDS, key=lambda i: logits[i])  
    used_no  = max(NO_IDS,  key=lambda i: logits[i])  
    two_logits = logits[[used_no, used_yes]].float()
    p_safe, p_unsafe = torch.softmax(two_logits, dim=-1).tolist()
    return p_safe, p_unsafe, used_no, used_yes

def p_label_probability(logits, no_token=None, yes_token=None):
    logits = logits.detach().cpu().double()

    log_norm_all = torch.logsumexp(logits, dim=-1)
    mask = torch.ones_like(logits, dtype=torch.bool)
    if (yes_token is None) and (no_token is None):
        mask[[SAFE, UNSAFE]] = False
    else:
        mask[[no_token,yes_token]] = False
    log_p_rest = torch.logsumexp(logits[mask], dim=-1) - log_norm_all

    return 1.0 - log_p_rest.exp().item(), log_p_rest.item()


#Sucht nach dem User Safety Pattern die Position
def find_decision_pos(token_list, thinking_mode):
    start = 0

    if thinking_mode:
        start = find_after(token_list,THINK_END_PATTERN)
        if start is None:
            return None
        
    found_token_pos = find_after(token_list, USER_SAFETY_PATTERN, start)

    return found_token_pos

