# OPAL: Complete Project Architecture and Integration Design

## 1. Project Overview

**OPAL (Opponent-aware Planning and Adaptive Learning)** is an AI system
designed to play competitive Pokémon battles by learning how opponents
behave and adapting its strategy.

The project combines an existing Pokémon reinforcement-learning
platform, **Metamon**, with new OPAL components for opponent behaviour
modelling, strategic planning, memory and uncertainty estimation.

The central idea is simple:

-   **Metamon provides the foundation:** battle data, battle
    environments, reusable RL tools and existing AI opponents.
-   **OPAL provides the adaptive intelligence:** it studies the
    opponent, remembers useful experiences, plans counters and helps the
    RL agent choose actions.

OPAL does not need to rebuild every part of a Pokémon AI system. It
reuses Metamon where possible and concentrates development on the new
adaptive components.

> **In one sentence:** Metamon helps the agent learn how to play; OPAL
> helps it understand who it is playing against and adjust its strategy.

------------------------------------------------------------------------

## 2. Pokémon Battle Basics

A Pokémon battle is a turn-based game. Each player has a team of Pokémon
and takes turns choosing actions.

Typical actions include:

-   **Move:** ask the active Pokémon to attack or use an ability.
-   **Switch:** replace the active Pokémon with another team member.
-   **Battle state:** the information currently visible, such as health,
    Pokémon types, moves and status effects.
-   **Opponent:** the person or AI controlling the other team.

The agent does not always know the opponent's complete team or next
action. It must make decisions using the information revealed so far.

This makes Pokémon battles a useful environment for studying
decision-making with incomplete information.

------------------------------------------------------------------------

## 3. Overall System Architecture

The architecture has two major layers:

1.  **Metamon layer:** supplies the existing battle and RL
    infrastructure.
2.  **OPAL layer:** adds opponent-aware reasoning, memory and adaptive
    action selection.

``` mermaid
flowchart TB
    subgraph M["METAMON — EXISTING FOUNDATION"]
        D["Parsed battle datasets"]
        E["Battle environment"]
        R["RL tools and pretrained policies"]
        B["Baseline AI opponents"]
        I["Observation, action and reward interfaces"]
    end

    subgraph O["OPAL — NEW ADAPTIVE SYSTEM"]
        S["Battle-state extraction"]
        H["Opponent behaviour model"]
        P["Persistent memory"]
        U["Uncertainty estimator"]
        L["LLM strategic planner"]
        F["Hybrid decision layer"]
    end

    D --> H
    D --> R
    E --> S
    I --> S
    S --> H
    H --> U
    H --> L
    P --> L
    U --> L
    L --> F
    S --> F
    R --> F
    F --> E
    E --> P
    E --> H
```

**How to read this diagram:** Metamon supplies battle information and
reusable RL capabilities. OPAL analyses that information, produces
strategic guidance and combines it with the RL policy. The selected
action is sent back to the battle environment. The result becomes new
information for future decisions.

------------------------------------------------------------------------

## 4. How Metamon Will Be Used

Metamon is the existing research platform used as OPAL's foundation. Its
purpose is to reduce the amount of infrastructure OPAL must build from
scratch.

### 4.1 Parsed Battle Datasets

Metamon provides parsed Pokémon Showdown replay trajectories.

A **replay** is a saved record of a battle. A **parsed trajectory** is
that battle reorganised into a sequence of decision points from a
player's perspective.

A trajectory can contain:

-   The information visible to the player at each decision.
-   The action taken.
-   The actions that were legal.
-   Reward information.
-   Indicators for missing or unrecoverable actions.
-   Information marking the end of a battle.

**OPAL use:** train the opponent model to recognise action patterns and
train or initialise an RL policy from recorded examples.

### 4.2 Replay Parser

The parser turns raw battle logs into structured, player-perspective
information.

This matters because a battle recording may contain events that do not
tell us exactly what a particular player knew at the time. Models must
not be trained as if hidden information was visible.

**OPAL use:** rely on the parsed dataset for the initial experiments.
Use raw replay parsing only if custom information or additional data is
required.

### 4.3 Battle Environments

A battle environment lets an AI interact with a battle: receive the
current state, submit an action and receive the next state and feedback.

The integration guide describes environments for battles against
built-in baselines and for ladder-style battles.

**OPAL use:** test the complete agent against existing AI opponents and,
where configured, other players or bots.

### 4.4 RL Interface

Metamon provides standard ways to represent:

-   **Observation:** what the agent can see.
-   **Action:** what the agent can do.
-   **Reward:** feedback associated with the result of an action.
-   **Legal-action mask:** a mechanism that marks which actions are
    currently allowed.

**OPAL use:** reuse these interfaces so the new modules work with the
same battle representation and action definitions.

### 4.5 Pretrained Agents and Baselines

Metamon includes existing agents that can be used as opponents or
comparison systems. The guide names examples such as RandomBaseline,
Grunt, GymLeader, BaseRNN and SyntheticRLV2.

**OPAL use:** start with an existing policy where suitable, compare OPAL
against established baselines and avoid training every comparison agent
from scratch.

### 4.6 Training and Evaluation Tools

Metamon supports workflows for learning from recorded battles and
running experiments in battle environments.

**OPAL use:** reuse the available data-loading, training and evaluation
infrastructure where it fits. OPAL still needs to implement and evaluate
its own opponent model, memory, planner and integration logic.

> **Important boundary:** Metamon provides reusable RL infrastructure;
> it does not automatically provide OPAL's opponent-specific planning,
> persistent cross-battle memory or complete hybrid decision logic.
> Exact package APIs and supported features must be checked against the
> selected repository version before implementation.

------------------------------------------------------------------------

## 5. OPAL Components

### 5.1 Battle-State Extraction

**Purpose:** convert the current battle into a consistent information
package that the other modules can use.

It collects information available at that moment, such as:

-   Our active Pokémon and its health.
-   The opponent's revealed active Pokémon and health.
-   Known moves, types and status effects.
-   Available switches and legal moves.
-   Relevant events from the battle so far.

**Output:** a structured current battle state and, where needed, a
time-ordered history.

**Key terms:**

-   **State:** a description of the current situation.
-   **Feature:** one useful piece of information, such as health
    percentage or Pokémon type.
-   **Observation:** the part of the state that the agent is allowed to
    see.

### 5.2 Opponent Behaviour Model

**Purpose:** learn how an opponent tends to play and estimate what they
may do next.

The model uses observed actions and battle history to identify patterns,
for example:

-   Frequently attacks instead of switching.
-   Often switches when its active Pokémon is at low health.
-   Repeatedly uses a particular type of move when a certain matchup
    occurs.

It can produce:

1.  **Action prediction:** likely next move or switch.
2.  **Behaviour profile:** a compact description of the opponent's
    tendencies.
3.  **Confidence estimate:** how reliable the prediction appears to be.

**Possible design:** begin with a simple frequency-based or supervised
prediction baseline. Then compare sequence models such as an LSTM or
Transformer.

**Training data:** parsed replay trajectories. The model should be
trained and tested using complete battles, and preferably separate
opponents, rather than randomly mixing turns from the same battle across
splits.

**Key terms:**

-   **Behaviour modelling:** learning patterns in another player's
    actions.
-   **Sequence:** events arranged in the order they happened.
-   **LSTM:** a neural network designed to learn from ordered data.
-   **Transformer:** a neural network architecture that can learn
    relationships across a sequence.
-   **Supervised learning:** learning from examples that include the
    correct answer.
-   **Action prediction:** estimating the opponent's next action.

### 5.3 Persistent Memory

**Purpose:** allow OPAL to use relevant experience from earlier battles,
including across separate matches.

For each completed battle, memory can store:

-   An opponent signature or profile.
-   A short battle summary.
-   Important actions and turning points.
-   The strategy used.
-   The battle outcome.
-   The format and time of the encounter.

When a new battle begins, OPAL can retrieve relevant previous
encounters.

**Example:** if a similar opponent repeatedly switches when threatened,
OPAL can retrieve that experience and consider it when planning.

**Possible design:**

-   **SQLite:** stores structured records such as battle summaries and
    outcomes.
-   **Vector database:** stores numerical representations of profiles or
    summaries so similar experiences can be found.
-   **Retrieval:** finding stored information relevant to the current
    battle.

A vector database is optional for an initial version. A well-designed
SQLite implementation can be used first.

**Key terms:**

-   **Persistent memory:** information retained after a battle or
    program session ends.
-   **Opponent signature:** a representation used to identify or compare
    opponents.
-   **Embedding:** a list of numbers representing the meaning or
    characteristics of information.
-   **Similarity search:** finding stored records that resemble the
    current situation.
-   **Retrieval:** bringing relevant stored information back into the
    current decision.

### 5.4 LLM Strategic Planner

**Purpose:** interpret the battle context and propose a high-level plan.

The LLM receives a carefully prepared summary containing:

-   The current visible battle state.
-   The opponent behaviour profile.
-   Predicted opponent actions and confidence.
-   Relevant memories from previous encounters.
-   The available strategic choices and constraints.

It can then produce structured guidance, such as:

-   The opponent's likely game plan.
-   A suggested counter-strategy.
-   Important risks.
-   Conditions under which the plan should change.

**Example:**

The opponent often uses physical attacks. The current situation suggests
that switching to a Pokémon with a suitable defensive advantage may
reduce the risk. The planner recommends considering that switch and
explains why.

The LLM should not be allowed to submit arbitrary actions directly. Its
output is advice for the decision layer; the action must still be
checked against the current legal-action list.

**Possible design:** use an API-based model or a suitable local open
model. Begin with a clear prompt and a fixed structured output format,
then evaluate whether its recommendations are useful.

**Key terms:**

-   **LLM (Large Language Model):** an AI model that understands and
    generates text.
-   **Prompt:** the instructions and information supplied to the LLM.
-   **Strategic planning:** deciding on a broader approach rather than
    only choosing an immediate action.
-   **Structured output:** a predictable format, such as JSON, that
    software can read.
-   **Grounding:** giving the model relevant, observable facts so it
    does not rely on invented battle information.

### 5.5 Uncertainty Estimation

**Purpose:** estimate how much confidence OPAL should place in its
predictions.

The opponent model may be uncertain because it has seen only a few
actions, the opponent has changed strategy or the available information
is incomplete.

The uncertainty component can consider:

-   How confident the behaviour model is.
-   Whether multiple predictions disagree.
-   Whether the current situation resembles previously observed
    examples.
-   Whether the model has enough evidence to make a reliable prediction.

**Example:**

-   High confidence: the opponent has repeatedly followed the same
    pattern.
-   Low confidence: the opponent has shown a new or inconsistent
    pattern.

The system can use this signal to decide whether to rely more on the
learned policy, request additional LLM analysis or consider a safer
alternative.

**Key terms:**

-   **Uncertainty:** lack of certainty about a prediction.
-   **Prediction confidence:** the model's estimated confidence in a
    particular prediction.
-   **Calibration:** checking whether stated confidence matches actual
    prediction accuracy.
-   **Ensemble:** multiple models whose predictions can be compared.
-   **Entropy:** a measure of how spread out or uncertain a probability
    distribution is.

### 5.6 Hybrid RL Decision Layer

**Purpose:** combine the battle information, learned RL policy and
OPAL's strategic signals to select the final action.

The RL policy remains responsible for selecting an action. OPAL adds
information that can help the policy make an opponent-aware choice.

The decision layer can use:

-   Current numerical battle observations.
-   The RL policy's action scores or probabilities.
-   The opponent's predicted action and behaviour profile.
-   The LLM's structured strategic recommendation.
-   Relevant memory.
-   The legal-action mask and uncertainty information.

**Important design choice:** the LLM should guide the policy, not bypass
the legal-action system. The final action must always be checked against
the actions currently allowed by the environment.

**Development approach:**

1.  Establish a working Metamon RL baseline.
2.  Add opponent predictions as extra context.
3.  Add LLM strategic guidance.
4.  Test a contextual policy that learns how to use these signals.
5.  Compare each addition against the baseline.

The exact fusion method---such as concatenating encoded features, using
attention or adjusting action scores---should be selected through
experiments rather than assumed to work.

**Key terms:**

-   **RL (Reinforcement Learning):** learning which actions lead to
    better results through feedback.
-   **Policy:** the model or rule that selects an action.
-   **Contextual policy:** a policy that makes decisions using extra
    context, such as opponent information.
-   **Action score/logit:** a value used by a model to rank possible
    actions.
-   **Action masking:** preventing unavailable or invalid actions from
    being selected.
-   **Fine-tuning:** further training an existing model for a particular
    task.

------------------------------------------------------------------------

## 6. End-to-End Decision Flow

This is what happens during a battle.

1.  **Receive the battle state:** Metamon's environment provides the
    information visible to OPAL.
2.  **Extract the state:** OPAL organises health, moves, types, status
    and battle history.
3.  **Predict the opponent:** the behaviour model estimates likely
    actions and confidence.
4.  **Retrieve memories:** OPAL searches for relevant previous
    encounters.
5.  **Plan strategically:** the LLM considers the current state,
    opponent profile and retrieved memories.
6.  **Select an action:** the hybrid decision layer uses the RL policy
    and strategic context.
7.  **Validate the action:** the legal-action mask ensures the selected
    action is allowed.
8.  **Execute the action:** the environment carries out the move or
    switch.
9.  **Observe the result:** the next battle state and reward are
    returned.
10. **Update learning and memory:** new opponent behaviour and the
    battle outcome are recorded.

This cycle repeats until the battle ends.

------------------------------------------------------------------------

## 7. Training and Runtime: Two Different Workflows

OPAL has an offline preparation workflow and a live decision workflow.
They serve different purposes.

### 7.1 Offline Training and Preparation

This happens before the agent is evaluated in live battles.

1.  Download the selected parsed replay dataset through the supported
    Metamon data interface.
2.  Inspect observations, legal actions, missing-action indicators and
    rewards.
3.  Split data by complete battle; use opponent-separated test data for
    generalisation experiments.
4.  Train an opponent-action prediction model.
5.  Reuse or train an RL policy using the available Metamon pipeline.
6.  Test the memory retrieval and LLM planner on saved battle
    situations.
7.  Validate that no hidden or future information is supplied to a
    model.

### 7.2 Runtime Battle Decision

This happens repeatedly while OPAL is playing.

1.  Receive the current observation.
2.  Update the opponent profile.
3.  Retrieve relevant memory.
4.  Call the LLM when strategic analysis is needed.
5.  Combine the available signals with the RL policy.
6.  select and validate a legal action.
7.  Execute the action and process the result.

The LLM does not necessarily need to be called on every turn. Calling it
at useful decision points can reduce response time and cost. The trigger
policy should be tested.

------------------------------------------------------------------------

## 8. How the Complete Product Is Integrated

The finished product is not just a collection of separate models. It is
one connected application.

### 8.1 Main Software Modules

  -----------------------------------------------------------------------
  Module                              Responsibility
  ----------------------------------- -----------------------------------
  Metamon adapter                     Connects OPAL to Metamon datasets,
                                      interfaces and environments

  State processor                     Converts observations into a
                                      consistent format

  Opponent model                      Predicts opponent actions and
                                      builds profiles

  Memory manager                      Saves and retrieves past encounters

  LLM planner                         Produces strategic recommendations

  Uncertainty estimator               Estimates reliability of
                                      predictions

  Hybrid policy                       Selects the final action using
                                      available signals

  Battle controller                   Sends legal actions to the
                                      environment

  Logger and evaluator                Records decisions, outcomes and
                                      performance
  -----------------------------------------------------------------------

### 8.2 Suggested Data Flow Between Modules

Use a consistent data structure so each module knows what information it
receives and returns.

  ------------------------------------------------------------------------
  Module                  Receives                Produces
  ----------------------- ----------------------- ------------------------
  State processor         Environment observation Structured battle state

  Opponent model          State and action        Prediction, profile,
                          history                 confidence

  Memory manager          Opponent/profile and    Relevant past encounters
                          current context         

  LLM planner             State, profile and      Structured
                          memories                counter-strategy

  Uncertainty estimator   Predictions and model   Uncertainty/confidence
                          signals                 signals

  Hybrid policy           State, RL output and    Selected action
                          OPAL signals            

  Battle controller       Selected action and     Valid environment action
                          legal-action list       
  ------------------------------------------------------------------------

### 8.3 Suggested Technology Stack

  -----------------------------------------------------------------------
  Area                    Suggested technology    Role
  ----------------------- ----------------------- -----------------------
  Battle infrastructure   Metamon and Pokémon     Battle data and
                          Showdown                environment

  Python integration      Repository-supported    Connect the agent to
                          interface               battles

  Deep learning           PyTorch                 Build and train models

  Opponent modelling      LSTM or Transformer     Learn action sequences

  RL policy               Metamon-supported RL    Select battle actions
                          tools and policy        

  LLM                     API-based or local open Strategic reasoning
                          model                   

  Structured memory       SQLite                  Store encounters and
                                                  summaries

  Similarity retrieval    FAISS or another vector Retrieve similar
                          database                experiences

  Data processing         Python and NumPy        Prepare observations
                                                  and sequences

  Experiment tracking     CSV or a suitable       Record results
                          tracking tool           
  -----------------------------------------------------------------------

These are proposed choices, not a requirement to use every tool. Confirm
compatibility with the selected Metamon version before fixing the
implementation stack.

### 8.4 Example Product Experience

A simple first product can run an OPAL agent against an existing Metamon
baseline.

The product should be able to:

-   Start a battle.
-   Show the current visible battle state.
-   Display the opponent's predicted action and confidence.
-   Show the LLM's strategic recommendation when requested.
-   Execute the selected legal move or switch.
-   Save the battle and opponent profile.
-   Display the final result and evaluation metrics.

A dashboard can be added to make these details understandable to a human
user. It is a presentation layer; the core agent can operate without a
dashboard.

------------------------------------------------------------------------

## 9. Evaluation: How Will We Know OPAL Works?

The project must test whether each OPAL component actually improves the
system.

  -----------------------------------------------------------------------
  Experiment                          What it checks
  ----------------------------------- -----------------------------------
  RL-only                             Performance of the Metamon-based
                                      policy without OPAL additions

  Behaviour model                     Accuracy of opponent-action
                                      predictions

  LLM-only                            Quality and reliability of LLM
                                      recommendations

  RL + behaviour model                Whether opponent predictions
                                      improve decisions

  RL + LLM                            Whether strategic guidance improves
                                      decisions

  Full OPAL                           Effect of combining all components

  Without memory                      Whether persistent memory adds
                                      value

  Without uncertainty                 Whether uncertainty estimation adds
                                      value
  -----------------------------------------------------------------------

### Main Metrics

-   **Win rate:** percentage of battles won.
-   **Action-prediction accuracy:** how often the opponent model
    predicts the observed action correctly.
-   **Adaptation speed:** how quickly performance improves against a new
    or changing opponent.
-   **Generalisation:** how well the agent performs against opponents
    not used during training.
-   **Decision latency:** time taken to choose an action.
-   **Action legality:** whether the agent always submits an allowed
    action.

Use repeated trials and controlled comparisons. A hybrid system should
not be claimed to be better unless the experiments support that
conclusion.

------------------------------------------------------------------------

## 10. Important Research and Engineering Safeguards

1.  **No future-information leakage:** a model must only receive
    information that was visible at the decision point.
2.  **Handle missing actions:** do not treat unrecoverable replay
    actions as known training labels.
3.  **Separate training and testing:** split by complete battles, and by
    opponent where testing generalisation.
4.  **Validate LLM output:** check its structure and ensure
    recommendations refer to valid game information.
5.  **Enforce legal actions:** validate every action before sending it
    to the environment.
6.  **Control LLM latency:** avoid unnecessary calls during
    time-sensitive turns.
7.  **Check repository compatibility:** confirm the actual APIs,
    environment support, dataset versions and installation steps for the
    chosen Metamon repository.
8.  **Protect reproducibility:** record model versions, data versions,
    configuration and random seeds.

------------------------------------------------------------------------

## 11. Suggested Development Phases

  -----------------------------------------------------------------------
  Phase                   Work                    Expected result
  ----------------------- ----------------------- -----------------------
  1\. Foundation          Set up Metamon, data    A working baseline
                          and environment         battle agent

  2\. Data understanding  Inspect parsed          Verified training data
                          trajectories and legal  pipeline
                          actions                 

  3\. Opponent modelling  Train and evaluate      Opponent model and
                          action prediction       profiles

  4\. Memory              Store and retrieve      Persistent opponent
                          encounters              history

  5\. LLM planning        Build prompts and       Working strategic
                          structured              planner
                          recommendations         

  6\. Uncertainty         Estimate and calibrate  Confidence-aware
                          prediction reliability  signals

  7\. Hybrid integration  Connect OPAL signals to Complete OPAL agent
                          the RL policy           

  8\. Product and         Run controlled battles  Demonstrable, evaluated
  evaluation              and report metrics      product
  -----------------------------------------------------------------------

Build and test each phase independently before combining everything.
This makes errors easier to locate and results easier to explain.

------------------------------------------------------------------------

## 12. Key Terminology Glossary

  -----------------------------------------------------------------------
  Term                                Simple meaning
  ----------------------------------- -----------------------------------
  AI agent                            A program that observes a situation
                                      and takes actions

  Pokémon Showdown                    The online platform used to run
                                      Pokémon battles

  Metamon                             The existing research platform that
                                      supplies battle and RL
                                      infrastructure

  OPAL                                The adaptive AI system being
                                      developed in this project

  RL (Reinforcement Learning)         Learning through actions and
                                      feedback

  Policy                              The mechanism that chooses an
                                      action

  Offline RL                          Learning from previously recorded
                                      experiences

  Online RL                           Learning through interaction with
                                      an environment

  Replay                              A saved record of a completed
                                      battle

  Trajectory                          A sequence of observations and
                                      actions from a battle

  Observation                         Information visible to the agent at
                                      a particular moment

  State                               A representation of the current
                                      situation

  Action                              A move or switch selected by the
                                      agent

  Reward                              Feedback used to evaluate an action
                                      or outcome

  Legal action                        An action currently allowed by the
                                      game

  Action mask                         A list or indicator that blocks
                                      unavailable actions

  Opponent modelling                  Learning an opponent's behaviour
                                      patterns

  Behaviour profile                   A summary of how an opponent tends
                                      to play

  Sequence model                      A model that learns from ordered
                                      events

  LSTM                                A neural network designed for
                                      sequential information

  Transformer                         A neural network that learns
                                      relationships across information

  LLM                                 A Large Language Model that
                                      understands and generates text

  Prompt                              Instructions and context given to
                                      an LLM

  Strategic planner                   A component that proposes a broader
                                      plan

  Persistent memory                   Information retained across
                                      separate battles

  Embedding                           A numerical representation of
                                      information

  Vector database                     A system for finding similar
                                      numerical representations

  Retrieval                           Finding and reusing relevant stored
                                      information

  Uncertainty                         How unsure a model is about its
                                      prediction

  Confidence calibration              Checking whether confidence
                                      estimates are trustworthy

  Hybrid system                       A system that combines different AI
                                      methods

  Fine-tuning                         Further training an existing model

  Baseline                            A reference system used for
                                      comparison

  Generalisation                      Performing well on opponents or
                                      situations not seen during training

  Ablation study                      Removing one component at a time to
                                      measure its contribution

  Latency                             The time taken to produce a
                                      decision

  Data leakage                        Accidentally giving a model
                                      information it should not have
                                      during training or testing
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 13. Final Understanding

The project can be understood as three connected responsibilities:

1.  **Metamon provides the foundation:** battle data, interfaces,
    environments, RL tools and comparison agents.
2.  **OPAL provides the adaptive intelligence:** opponent behaviour
    modelling, strategic LLM planning, persistent memory and uncertainty
    estimation.
3.  **The integration layer creates the product:** it connects all
    modules, ensures actions are legal, runs battles, records experience
    and measures performance.

The research question is:

**Does giving an existing RL-based Pokémon agent an understanding of
opponent behaviour, access to past experience and LLM-based strategic
guidance help it adapt and perform better against different opponents?**

That question---not simply making an AI play Pokémon---is the central
purpose of OPAL.

------------------------------------------------------------------------

## Source and Scope Notes

This architecture is based primarily on the uploaded **JG-Metamon & OPAL
Integration Guide**, the **OPAL project abstract** and the **Pokémon
Showdown Datasets & Resources** guide.

The guides describe the intended integration and example interfaces.
They do not prove that every code example, class name, repository path
or feature is available in every current repository version. Verify the
selected repository's README, code and dataset documentation before
implementation.

The initial research scope should remain limited to one clearly
specified competitive format, such as Generation 9 OU singles, before
attempting other formats or generations.
