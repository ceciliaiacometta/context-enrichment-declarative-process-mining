import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier

def cba_violation_discovery_beam(
    activations: pd.DataFrame,
    base_constraint: str,
    attributes: list,
    min_confidence: float,
    max_depth: int = 2,
    beam_width: int = 15  
):
    #Target 'violated'
    y = activations['label'].map({'violated': 1}).fillna(0).astype(int)
    total_violations = y.sum()

    if total_violations == 0:
        return []

   
    beam = [{
        'attributes': [],
        'conditions': [],
        'mask': pd.Series(True, index=activations.index),
        'confidence': y.mean(),
        'viol_recall': 1.0
    }]

    final_candidates = []

    def get_all_valid_conditions(attr, current_mask):
        col = activations.loc[current_mask, attr]
        y_sub = y[current_mask]
        valid_conds = []

        if len(col) < 1 or y_sub.nunique() < 2:
            return valid_conds

        #BINARY/BOOLEAN CHECK
        unique_vals = set(col.unique())
        if unique_vals.issubset({0, 1, True, False}):
            for val in list(unique_vals):
                mask = current_mask & (activations[attr] == val)
                if not mask.any(): continue
                conf = y[mask].mean()
                if conf >= min_confidence:
                    valid_conds.append(('==', val, mask, conf))
            return valid_conds 

        #NUMERIC (Decision Tree Splits)
        elif pd.api.types.is_numeric_dtype(col):
            tree_model = DecisionTreeClassifier(max_depth=3)
            tree_model.fit(col.values.reshape(-1, 1), y_sub)
            t = tree_model.tree_

            def get_leaf_intervals(node, low, high):
                if t.feature[node] != -2:
                    threshold = t.threshold[node]
                    get_leaf_intervals(t.children_left[node], low, min(high, threshold))
                    get_leaf_intervals(t.children_right[node], max(low, threshold), high)
                else:
                    mask = (activations[attr] > low) & (activations[attr] <= high)
                    full_mask = current_mask & mask
                    if full_mask.any():
                        conf = y[full_mask].mean()
                        if conf >= min_confidence:
                            valid_conds.append(('between', (low, high), full_mask, conf))

            get_leaf_intervals(0, -float('inf'), float('inf'))

        #CATEGORICAL
        elif pd.api.types.is_object_dtype(col):
            stats = y_sub.groupby(col).agg(['mean', 'count'])
            total_sum = y_sub.sum()
            total_count = len(y_sub)

            for val, row in stats.iterrows():
                conf_inc = row['mean']
                count_inc = row['count']
                
                if conf_inc >= min_confidence:
                    mask_inc = current_mask & (activations[attr] == val)
                    valid_conds.append(('==', val, mask_inc, conf_inc))
                
                count_exc = total_count - count_inc
                if count_exc > 0:
                    conf_exc = (total_sum - (conf_inc * count_inc)) / count_exc
                    if conf_exc >= min_confidence:
                        mask_exc = current_mask & (activations[attr] != val)
                        valid_conds.append(('!=', val, mask_exc, conf_exc))
        
        return valid_conds

    #BEAM SEARCH
    for depth in range(1, max_depth + 1):
        new_beam = []
        for state in beam:
            used_attrs = set(state['attributes'])
            for attr in attributes:
                if attr in used_attrs: continue

                results = get_all_valid_conditions(attr, state['mask'])
                for op, val, new_mask, conf in results:
                    if depth > 1 and new_mask.sum() == state['mask'].sum():
                        continue

                    #Calculate how many 'violated' instances this rule captures
                    violations_captured = y[new_mask].sum()
                    current_viol_recall = violations_captured / total_violations

                    candidate = {
                        'attributes': state['attributes'] + [attr],
                        'conditions': state['conditions'] + [(attr, op, val)],
                        'mask': new_mask,
                        'confidence': conf,
                        'viol_recall': current_viol_recall,
                        'mask_sum': int(new_mask.sum())
                    }
                    new_beam.append(candidate)
                    final_candidates.append({**candidate, 'base_constraint': base_constraint})

        if not new_beam: break
        
        #Sort by confidence in violation, then by violation recall
        new_beam = sorted(new_beam, key=lambda x: (x['confidence'], x['viol_recall']), reverse=True)[:beam_width]
        beam = new_beam

    return final_candidates

def coordinator_selection(candidates: list, top_k: int = 10):
    candidates_sorted = sorted(candidates, key=lambda x: (x['confidence'], x['viol_recall']), reverse=True)
    selected = []
    already_seen = set()

    for c in candidates_sorted:
        rule_text = []
        for attr, op, val in c['conditions']:
            val_str = str(val)
            rule_text.append((attr, op, val_str))
        
        identifier = tuple(sorted(rule_text))
        
        if identifier not in already_seen:
            duplicate = False
            for s in selected:
                if s['conditions'] == c['conditions']:
                    duplicate = True
                    break
            
            if not duplicate:
                selected.append(c)
                already_seen.add(identifier)
        
        if top_k and len(selected) >= top_k: 
            break
    return selected

if __name__ == "__main__":
#     data = pd.DataFrame({
#     'CaseID':['C1','C2','C3','C4','C5','C6','C7','C8','C9','C10'],
#     'Timestamp':['2026-03-01T09:02:00','2026-03-01T09:12:00','2026-03-01T10:02:00','2026-03-01T10:22:00',
#                  '2026-03-01T11:02:00','2026-03-01T11:22:00','2026-03-01T12:02:00','2026-03-01T12:22:00',
#                  '2026-03-01T13:02:00','2026-03-01T13:22:00'],
#     'Resource':['Carol','Alice','Alice','Alice','Carol','Alice','Carol','Alice','Carol','Alice'],
#     'CustomerType':['Regular','VIP','Regular','Regular','VIP','Regular','Regular','VIP','Regular','Regular'],
#     'OrderValue':[140,320,850,90,650,280,160,420,710,110],
#     'RiskLevel':['Low','Low','High','Low','High','Low','High','Low','Low','Low'],
#     'label': ['satisfied','satisfied','satisfied','violated','satisfied','satisfied','satisfied','satisfied','satisfied','satisfied']
# })

#     data = pd.DataFrame({
#     'CaseID':['C1','C2','C10'],
#     'Timestamp':['2026-03-01T10:00:00','2026-03-01T10:10:00','2026-03-01T14:30:00'],
#     'Resource':['System','System','System'],
#     'CustomerType':['Regular','VIP','Regular'],
#     'OrderValue':[140,320,110],
#     'RiskLevel':['Low','Low','Low'],
#     'label': ['satisfied','violated','satisfied']

# })

#     data = pd.DataFrame({
#     'CaseID':['C2','C3','C5','C8','C9'],
#     'Timestamp':['2026-03-01T09:20:00','2026-03-01T10:18:00','2026-03-01T11:18:00','2026-03-01T12:30:00','2026-03-01T13:10:00'],
#     'Resource':['Manager2','Manager1','Manager2','Manager1','Manager2'],
#     'CustomerType':['VIP','Regular','VIP','VIP','Regular'],
#     'OrderValue':[320,850,650,420,710],
#     'RiskLevel':['Low','High','High','Low','Low'],
#     'label': ['satisfied','violated', 'satisfied', 'satisfied', 'satisfied']

# })

#     data = pd.DataFrame({
#     'CaseID':['C1','C2','C3','C4','C5','C6','C7','C8','C9','C10'],
#     'Timestamp':['2026-03-01T09:00:00','2026-03-01T09:10:00','2026-03-01T10:00:00','2026-03-01T10:20:00',
#                  '2026-03-01T11:00:00','2026-03-01T11:20:00','2026-03-01T12:00:00','2026-03-01T12:20:00',
#                  '2026-03-01T13:00:00','2026-03-01T13:20:00'],
#     'Resource':['Alice','Carol','Dave','Carol','Alice','Dave','Alice','Carol','Alice','Dave'],
#     'CustomerType':['Regular','VIP','Regular','Regular','VIP','Regular','Regular','VIP','Regular','Regular'],
#     'OrderValue':[140,320,850,90,650,280,160,420,710,110],
#     'RiskLevel':['Low','Low','High','Low','High','Low','High','Low','Low','Low'],
#     'label': ['satisfied','satisfied','violated','satisfied','violated','satisfied','violated','satisfied','satisfied','satisfied']

# })
    
    data = pd.DataFrame({
    'CaseID':['C1','C2','C3','C5','C6','C7','C8','C9','C10'],
    'Timestamp':['2026-03-01T09:35:00','2026-03-01T09:55:00','2026-03-01T11:00:00','2026-03-01T12:05:00',
                 '2026-03-01T12:10:00','2026-03-01T12:55:00','2026-03-01T13:05:00','2026-03-01T13:55:00','2026-03-01T14:05:00'],
    'Resource':['Courier1','Courier2','Courier1','Courier2','Courier1','Courier2','Courier1','Courier2','Courier1'],
    'CustomerType':['Regular','VIP','Regular','VIP','Regular','Regular','VIP','Regular','Regular'],
    'OrderValue':[140,320,850,650,280,160,420,710,110],
    'RiskLevel':['Low','Low','High','High','Low','High','Low','Low','Low'],
    'label': ['satisfied','satisfied','satisfied','satisfied','violated','satisfied','satisfied','satisfied','satisfied']

})
    


    target_attributes = ['Resource', 'CustomerType', 'OrderValue', 'RiskLevel']
    # Now detecting what causes VIOLATIONS
    raw_rules = cba_violation_discovery_beam(
        data, 
        #base_constraint='Response(Register Order, Pack Items)', 
        #base_constraint='ChainPrecedence(Close Order, Send Invoice)',
        #base_constraint='NotResponse(Manager Approval, Send Invoice)',
        #base_constraint='NotRespondedExistence(Receive Order, Fraud Check)',
        base_constraint='NotPrecedence(Ship Order, Recheck Information)',
        attributes=target_attributes, 
        min_confidence=0.0
    )
    
    final_rules = coordinator_selection(raw_rules, top_k=5)

    print(f"{'RULE':<8} | {'CONF':<7} | {'VIOL_RECALL':<11} | {'CONDITION'}")
    print("-" * 90)

    for i, s in enumerate(final_rules):
        cond_str = " AND ".join([f"{attr} {op} {val}" for attr, op, val in s['conditions']])
        print(f"Rule {i+1:<3} | {s['confidence']:<7.3f} | {s['viol_recall']:<11.3f} | {cond_str}")

    # 2. Get unique candidates from your existing coordinator
    final_rules = coordinator_selection(raw_rules, top_k=5)


    min_conf_threshold = 0.7
    min_recall_threshold = 0.7

    print(f"Filtering rules with Conf >= {min_conf_threshold} and Viol_Recall >= {min_recall_threshold}\n")
    print(f"{'TEMPLATE OUTPUT':<60} | {'V_CONF':<7} | {'RECALL'}")
    print("-" * 85)

    for s in final_rules:
        # Apply the minimum checks
        if s['confidence'] >= min_conf_threshold and s['viol_recall'] >= min_recall_threshold:
            
            # Parse the base constraint (e.g., "Response(ER Registration, CRP)")
            # Split into: Template name, Activator, and Target
            base = s['base_constraint']
            template_name = base.split('(')[0]
            params = base.split('(')[1].replace(')', '').split(',')
            activator = params[0].strip()
            target = params[1].strip()

            cond_str = " AND ".join([f"{attr} {op} {val}" for attr, op, val in s['conditions']])

            # Format: Name(Activator AND Conditions, Target)
            output_str = f"{template_name}({activator} AND {cond_str}, {target})"
            
            print(f"{output_str:<60} | {s['confidence']:<7.3f} | {s['viol_recall']:.3f}")


