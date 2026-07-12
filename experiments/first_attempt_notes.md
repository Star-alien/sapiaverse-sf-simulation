# First attempt notes

ran initial simulation — 96.7% yes, clearly wrong
the only no vote was the food delivery driver
which makes sense but 1/30 is not a simulation
its just vibes

tried changing the prompt slightly — still 96.7%
the model really wants to be agreeable

hypothesis: the prompt framing is the problem
"cap exploitative fees" is not neutral language

second hypothesis: llama specifically is bad at
political neutrality, might try mixtral

also: my income distribution might be off
i have 6 agents at $150K+ which is ~20% of sample
real SF is 27% at $150K+ so actually slightly
underrepresented — not the main issue though

the devil's advocate step is the most interesting
fix — forcing the model to argue the other side
before finalizing the vote. drew okafor flipped
no→yes, rosa garcia flipped no→yes. that's the
kind of genuine deliberation the stanford paper
talks about in the reflection mechanism.

need to document: social influence had zero effect
even after fixes. everyone held their position
when shown neighborhood voting patterns. not sure
if thats realistic or a model limitation. in real
life social pressure moves votes. something to fix.
