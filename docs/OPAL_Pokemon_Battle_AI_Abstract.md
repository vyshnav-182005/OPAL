# **OPAL** 

Opponent-aware Planning and Adaptive Learning 

A Hybrid Reinforcement Learning and Large Language Model Framework for Competitive Pokémon Battles 

## **ABSTRACT** 

Competitive Pokémon battles require agents to make decisions under uncertainty, manage limited resources, predict opponent actions and adapt strategies throughout a match. Rule-based systems and reinforcement learning (RL) agents can learn effective battle policies, but may struggle to interpret diverse opponent behaviours and adapt to previously unseen strategies. Large Language Models (LLMs), in contrast, offer contextual reasoning and strategic planning, but can be unreliable when selecting precise turn-by-turn actions involving complex battle mechanics. **This project proposes OPAL (Opponent-aware Planning and Adaptive Learning)** , a hybrid AI framework integrating RL, LLM-based strategic reasoning and opponent modelling to develop an adaptive Pokémon battle agent. Using Pokémon Showdown as the battle environment, an RL-based policy selects legal battle actions, while an LLM-based planner analyses battle context, interprets opponent behaviour and proposes high-level counter-strategies. An opponent-modelling component builds behavioural profiles from observed actions, switching patterns and move preferences. A persistent memory mechanism stores previous encounters and successful or unsuccessful strategies. The framework also estimates uncertainty to distinguish reliable behavioural patterns from incomplete observations and adjust its decisions accordingly. The agent will be evaluated against rule-based, RL-only, LLM-only and hybrid baselines across familiar and unseen opponents. Performance will be measured using battle win rate, opponent-action prediction accuracy, adaptation speed, generalization and decision latency. The project investigates whether combining learned battle policies with memory-grounded strategic reasoning can improve adaptation to diverse opponents while maintaining competitive performance against unfamiliar strategies. 

**Keywords:** Pokémon Battle AI, Reinforcement Learning, Large Language Models, Opponent Modelling, Adaptive Decision-Making, Strategic Planning, Persistent Memory. 

## **Why Does Pokémon Need This Innovation?** 

Pokémon battles are a useful testbed for adaptive decision-making because winning is not determined by move strength alone. An agent must reason about type matchups, move effects, switching, status conditions, limited team resources and information that may only become visible during a match. The opponent's next action is unknown, so the agent must make decisions from incomplete information and revise its beliefs as the battle unfolds. This creates a meaningful setting for investigating AI that can learn from opponents instead of relying on a fixed strategy. 

### **Strategic diversity** 

### **Hidden and incomplete information** 

Players use offensive, defensive, status-based and switching The opponent's full team, moves and intentions may not be strategies. A fixed policy may become predictable or brittle. revealed. The agent must reason under uncertainty. 

### **Learning across encounters** 

### **Complementary AI capabilities** 

Opponents may repeat patterns or change tactics. Retaining RL learns action policies from experience; LLMs can interpret experience can help the agent adapt instead of starting from context and formulate strategic plans. Their combination can be scratch. tested against either alone. 

## **Proposed System Architecture** 

The system combines battle-state extraction, opponent modelling, persistent memory, LLM-based strategic planning and RL-based action selection. 

OPAL  |  RESEARCH PROJECT ABSTRACT 

1 



<!-- Start of picture text -->
POKÉMON SHOWDOWN BATTLE ENVIRONMENT<br>Battle state • teams • legal actions • battle history<br>BATTLE STATE EXTRACTION<br>HP • types • moves • status • switches • revealed information<br>OPPONENT BEHAVIOUR MODEL PERSISTENT MEMORY<br>Patterns • likely actions Past encounters • profiles<br>confidence and uncertainty successful/failed strategies<br>LLM STRATEGIC PLANNER<br>Interprets context • retrieves experience • proposes counter-strategy<br>RL BATTLE POLICY   →   EXECUTE LEGAL ACTION<br>Selects move or switch • receives outcome feedback<br>Feedback updates opponent model, memory and future decisions<br><!-- End of picture text -->

## **Research Objectives** 

- Develop an RL-based battle policy that selects only valid moves and switches. 

- Model opponent behaviour from observed actions and estimate prediction confidence. 

- Use an LLM planner and persistent memory to generate and refine opponent-specific counter-strategies. 

- Evaluate adaptation and generalization against familiar and previously unseen opponents. 

## **Evaluation Plan** 

The initial environment will be Pokémon Showdown using one fixed competitive singles format to control experimental complexity. Baselines will include rule-based, RL-only, LLM-only and basic RL–LLM agents. Tests will cover repeated matches against familiar opponents, held-out opponents and opponents that change strategy. Metrics will include win rate, action-prediction accuracy, adaptation speed, performance against unseen opponents and decision latency. Ablation studies will measure the contribution of memory, opponent modelling and uncertainty estimation. 

## **Expected Contribution** 

OPAL aims to provide an experimentally evaluated framework for opponent-adaptive Pokémon battling. Its central contribution is to investigate how learned action policies can be combined with LLM-guided planning, uncertainty-aware opponent modelling and persistent experience to support adaptation across encounters. The project will test this claim through controlled comparisons and ablation studies rather than assuming the hybrid approach is automatically superior. 

## **Suggested Initial Technology Stack** 

|**Battle environment**|Pokémon Showdown|
|---|---|
|**Python integration**|poke-env|
|**RL and modelling**|PyTorch; PPO or offline-trained policy; Bayesian or sequence-based opponent model|



OPAL  |  RESEARCH PROJECT ABSTRACT 

2 

**LLM and memory** API-based or compact open model; SQLite and retrieval-based memory 

Scope note: Begin with one clearly specified competitive format (for example, Generation 9 singles) before attempting transfer to other formats or generations. Finalize the novelty claim only after systematic comparison with existing Pokémon battle agents. 

OPAL  |  RESEARCH PROJECT ABSTRACT 

3 

