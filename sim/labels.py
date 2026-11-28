"""Names of rules and the roles they play in the analysis plan."""
RIVALS = ['dictator', 'vote', 'median', 'mean', 'trimmed', 'plurality', 'republic', 'context', 'selector', 'mixture',
          'republic_appeal', 'context_appeal', 'switch_matched']
MECH = ['switch_matched', 'random_review', 'runnerup_review', 'eta0']
CTRL = ['always', 'switch_full', 'lookahead_all', 'minimax']
LABEL = dict(dictator='Best single seat (validation)', vote='Equal vote', median='Median (mid-value select)', mean='Mean',
             trimmed='Trimmed mean', plurality='Plurality', republic='Fixed-weight vote', context='Context-weighted vote',
             selector='Learned selector', mixture='Verified mixture', republic_appeal='Fixed-weight vote + appeal',
             context_appeal='Context-weighted vote + appeal', switch_matched='Audited rotation (matched)',
             random_review='Random review (matched)', runnerup_review='Runner-up-only review', eta0='Appeal, no burden of proof',
             always='Appeal at every sample', switch_full='Audited rotation, every sample', lookahead_all='All-candidate audit (5 evaluations)',
             minimax='Audit model as controller', appeal='Equal vote + minority appeal',
             solo0='Solo H-infinity', solo1='Solo sliding mode', solo2='Solo tube MPC', solo3='Solo adaptive', solo4='Solo disturbance observer')
