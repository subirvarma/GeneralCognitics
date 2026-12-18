---
layout: default
title: " A Functional Model for Cognition and Memory"
---

# A Functional Model for Cognition and Memory

## Introduction

Large language models are remarkably capable, yet their design departs from the brain in ways that account for several of their limitations. They spend a fixed amount of computation on every token regardless of difficulty. They carry their past in a context window whose cost grows quadratically with length, and retrieval from very long contexts is unreliable. They pass little of their internal state from one token to the next, since most of the final latent state is discarded once a token is emitted. And they cannot lay down new long-term memories during use (Summerfield and Stachenfeld, 2026). The brain, in contrast, maintains a recurrent latent state, stores experience as discrete episodes that are recalled selectively, and spends more effort on hard problems than on easy ones. This paper proposes an architecture, called IM-LEPP2, that builds these properties into a language and cognition model.

This is the third in a series of papers on models of cognition based on the energy minimization principle. The first, *Generative AI as an Effective Theory of Cognition*, proposed the Latent Energy-based Predictive Processing (LEPP) model, in which sensory signals are translated into latent representations by a predictive coding pipeline, and the latents evolve in time through a prediction module that minimizes an energy function. LEPP models a neo-cortical column. Columns connected to sensory modules predict what we see and hear, and these predictions become our perceptions. Columns can also be stacked, so that higher levels predict the latents of lower ones, giving a hierarchy of predictions that underlies thinking. The second paper, *A Hierarchical Energy-Based Model for Multimodal Cognition*, introduced the Integrated Multimodal LEPP (IM-LEPP). It adds a central hub, modeled on the anterior temporal lobe (ATL), that integrates signals from vision, language and memory into an amodal latent state, which is fed back to the prediction modules of each modality.

IM-LEPP2 extends this model in three ways. In the second paper, memory was a source of conditioning information whose organization was left open. Here it is a worked-out component, the energy function used by the prediction modules was only sketched, and the language hierarchy was described at a high level. The contributions of this paper are:

1. **A model of working and episodic memory** based on Baddeley's working memory framework and Event Segmentation Theory (EST; Zacks et al., 2007). The stream of working-memory states is segmented into episodes when prediction error is high, episodes are stored in a hippocampus-like store, and they are recalled by associative (kNN) match under the control of an executive controller. We use these theories as inspiration rather than implementing them in full.
2. **An explicit model of the energy function and its inference.** Prediction is performed by gradient descent on a learned energy function $E_W$, with a variable number of steps determined by a halting rule, and we describe its training.
3. **A temporal hierarchy for language**, in which a character or phoneme pipeline feeds a word-level pipeline, whose predictions in turn condition the lower level, together with an interface from the word level to episodic memory through the ATL hub.
4. **A mapping to the Transformer and its recent variants.** We show where IM-LEPP2 and Transformers share the same two operations, non-parametric memory access followed by parametric prediction, and where they differ.

IM-LEPP2 combines elements that appear separately in the literature. Like a recurrent network, it carries a latent state forward in time. Like a Transformer, it has access to its history through a non-parametric store, but it reads from selected episodes rather than the entire past, in the spirit of recent episodic-memory language models (Fountas et al., 2025) and retrieval-augmented generation. Its prediction module is an explicit energy minimizer, related to Energy-Based Transformers (Gladstone et al., 2025) and iterative energy-based reasoning (Du et al., 2022), while its recurrent reasoning in latent space relates to HRM, TRM, Geiping et al. (2025) and GRAM (Baek et al., 2026). What distinguishes IM-LEPP2 is the combination: a recurrent latent state, a surprisal-segmented episodic store, an explicit energy function with variable-step inference, and multimodal grounding through a central hub.

The correspondence with Transformers is close enough to be instructive. A Transformer block uses multi-head self-attention (MHSA) to read from its history and a feed-forward network (FFN) that acts as a key-value parametric memory (Geva et al., 2021). In IM-LEPP2 the cross-attention over working or recalled memory plays the role of MHSA, and the minimization of $E_W$ plays the role of the FFN, with each gradient step roughly corresponding to one Transformer block. Several results show that Transformer blocks can implement gradient descent steps on an implicit energy in in-context regression settings (von Oswald et al., 2023; Yang et al., 2023). IM-LEPP2 makes this energy explicit, so that the number of steps can adapt to the difficulty of the prediction and the energy value itself can signal how close the prediction is to a minimum.

Finally, we note the status of this work. This paper presents the architecture and algorithms of IM-LEPP2. [Empirical evaluation is left for future work.] The design makes several testable predictions: (a) accuracy on tasks that require variable amounts of reasoning should improve as the number of inference steps grows, (b) the converged energy should correlate with prediction correctness, and (c) surprisal-based episode boundaries should support better recall than fixed-length chunking. Consolidation of episodes from the hippocampal store into the cortical parameters is also outside the scope of this paper.

The rest of this paper is organized as follows. Section 2 summarizes what is known about the organization of memory in the brain. Section 3 describes the IM-LEPP2 model, its modules, and their interactions. Section 4 compares IM-LEPP2 with Transformers, and with Looped, Universal and Full-Bandwidth Transformers, along three axes: memory mechanisms, latent state definitions, and prediction techniques. Section 5 relates it to recent recurrent language models, and Section 6 to reasoning models. Section 7 gives the algorithms for episodic memory access, the design and training of the energy function, and halting.

*Terminology.* Working memory denotes the multimodal contents of the ATL hub at the current moment. Episodic memory (long-term memory in Baddeley's framework) denotes the store of past episodes, where an episode is a segmented sequence of working-memory states.


## Organization of Memory in the Brain

Memory is integral to cognitive functions in the brain, and in this section we will survey a framework that has been proposed on how it is organized, both functionally as well as biologically in the various parts in the brain. 
The description is based on the book [Memory](https://dn760107.eu.archive.org/0/items/MemoryUltimate/Mnemonics/Alan%20Baddeley%20-%20Memory%20(2017).pdf) by Baddeley, Eysenck and Anderson. 
In the following sections we will connect this framework with the way memory is implemented memory in IM-LEPP2 and Transformer based LLMs.

Human memory can be classified into the following types:

- **Short Term Memory or STM:** This involves simple retention of small amounts of information, tested either immediately or after a short delay. When tested using a sequence of digits, it has been shown that STM capacity is limited to about 6 to 7 digits in most people. Later it was suggested that memory capacity is limited not by the number of items to be recalled, but the number of chunks, where a chunk is defined as a sub-sequence within the larger digit sequence.

  Verbal STM has been modeled using the concept of a phonological loop, which has two sub-components: a short term store and an articulatory rehearsal process. The store is assumed to be limited in capacity and decays within a few seconds, however sound traces can be refreshed by sub-vocal rehearsal (saying the items to yourself). The 6 or 7 limit in STM arises due to the fact that we can say a few digits in sequence before the first digit fades away. Thus this theory posits that STM is based solely on sound, and not on the meaning of the objects being memorized. Long Term Memory or LTM on the other hand is based on semantic content or meaning of the objects being memorized. STM for visual items can also utilize the phonological loop as long as they are nameable.

  STM also exists for visual objects, and has two components, one concerned with spatial memory (where?) and the other concerned with memory for the objects themselves (what?). Spatial location memory shows forgetting over a period of seconds, while object memory is highly accurate to about 4 items, and does not decline. However if we try to remember more than 4 objects, then performance does begin to decline.
Experiments done on patients with brain related impairments have shown that STM and LTM are supported by different regions of the brain, since there have been people in whom one type of memory is impaired while leaving the other type intact.

![](https://subirvarma.github.io/GeneralCognitics/images/stat206.png) 

Figure 1: The Baddeley Working Memory Framework
 
- **Working Memory or WM:** The working memory system not only temporarily stores information, but is also able to manipulate it, thus allowing people to perform complex cognitive functions such as reasoning, learning and comprehension. An example in which working memory would be utilized is when we are adding two multi-digit numbers. This requires us to hold the results of addition of the earlier digits in phonological STM while continuing to add the subsequent digits, with the numbers themselves occupying short term visual memory.

  In order to explain WM, Baddeley proposed the framework shown in figure 1. It has several components, starting with the **phonological loop** that holds sequences of acoustic or speech based patterns and is the same as the verbal STM. The **visuo-spatial sketchpad**  performs a similar function for for visually and/or spatially encoded items and arrays. 
  The whole system is controlled by a **Central Executive**, whose job is to focus attention on a limited number of items or tasks at any one time and serves as a controller for the whole system. In the addition example for instance, the two numbers to be added would be in visual-spatial sketchpad, while the results of the addition would end up in the phonological loop, while the Central Executive decides which two digits to focus on and also does the actual addition.
  
  Under the control of the Central Executive, we are able to mentally manipulate objects that are in the visuo-spatial sketchpad, for example mentally rotate an object. As in the addition example, the phonological loop and the visuo-spatial sketchpad often work together to enhance performance. Since the Central Executive can only focus on a few items at a time, sometimes the information coming through the senses can interfere with the information in the phonological loop and the visuo-spatial sketchpad and vice-versa.
  
  Baddeley also added Long Term Memory or LTM to the WM framework (we will also refer to it as Episodic Memory in this paper). The LTM was added to take into account the fact that sometimes our attention is focussed on objects or sounds that are not located in the phonological loop or the visuo-spatial sketchpad, and hence must have been retrieved from LTM. In order to interface the LTM with the Central Executive, he introduced the  the **Episodic Buffer** or EB, which he assumed is a storage system that can hold about four to six chunks of information in amodal code. As a result of the multi-modality, he hypothesized that the EB also holds information from the phonological loop and the visuo-spatial sketchpad, and thus acts as a link between the various sub-systems as shown in figure 1. According to the model, information is retrieved from the episodic buffer through conscious awareness, thus linking the working memory model with [Baar's theory of consciousness](https://ccrg.cs.memphis.edu/assets/papers/1988/Baars-A%20Cognitive%20Theory%20of%20Consciousness.pdf) (a shorter description can be found [here](https://tilde.ini.uzh.ch/~kiper/Baars_1.pdf)). Thus working memory in the Baddeley framework is identical to the Global Workspace proposed by Baar as a model for consciousness since in both cases conscious awareness serves the function of pulling together separate streams of information from various senses (and memory) and binding them into perceived objects and scenes.
Recent evidence suggests that the Episodic Buffer functions as "display" system for infomation coming in from the various sources, however active manipulation of the objects in the Episodic Buffer is done elsewhere, in the blocks labeled as semantics in figure 1.

  The amodal contents of the EB gets periodically gets aggregated into larger chunks or episodes and stored into the LTM, and these constitute our memory. The process of chunking has been clarified in recent years and is described below. During the process of memory recall, one or more episodes from the LTM are chosen and these are fed into the audio-visual generation systems and then to the visuo-spatial sketchpad (and the phonological loop) to generate our 'inner eye', i.e., our ability to imagine events and sounds from our past. Note that the process of recall is under the control of the Central Executive, so that we are not constantly reminiscing about the past. Ultimately the recalled memory makes its way into the EB, so that at any one time, the EB has information about what is happening currently in real time, as well as a few representations for information that has been recalled from the LTM.
 
- **Episodic Memory:** The concept of episodic memory was introduced by [Endel Tulving](https://turing.iimas.unam.mx/~luis/cursos/MARE2025-2/lecturas/Tulving.pdf) in 1972 to emphasize the difference between the recollection of specific events stamped by time and location, vs semantic memory which is generalized knowledge of the world. Episodic memory enables "mental time travel", allowing us to relive past episodes as well "travel forward" and anticipate future events. It is thought that episodic memory is accumulated and consolidated to form the basis for semantic memory, so that disruption to the episodic memory system also leads to inability to form semantic memory. Episodic memory is also called fast memory since it requires just a single episode to store information, while semantic memory storage happens over a longer time scale. Encoding and retrieval of episodic memory is easier if the material is meaningful and well organized, i.e., episodic memory is encoded at a higher semantic level compared to sound or vision traces that we encountered for STM. When trying to store a word in episodic memory, it helps if there is an image associated with the word, so that the word can be recalled both visually and verbally.

  There is a special category of episodic memory called autobiographical memory, and this refers to memories that we hold regarding ourselves and our relations to the world around us. Some aspects of autobiographical memory are semantic in nature, such as facts about ourselves (our phone number for example). Autobiographical memory has been investigated using diary studies, and it has been found that the recall level decreases as time passes, but this also depends on the nature of recall cues provided, with who, what and where cues providing better recall then when cues. Also in general more frequent recall helps to retain the item in memory. Within this category, the concept of flashbulb memory has been proposed to capture the case when some event is recalled with almost photographic detail provided extreme emotion coincided with its actual occurrence.

- **Semantic Memory:** This is defined as general knowledge of the world and is not tied down to a specific time or place. The pre-frontal cortex or PFC has been shown to be involved in semantic memory, while episodic memory is associated with the hippocampus. Semantic memory is organized in the brain on the basis of semantic relatedness or semantic distance, i.e., how closely related pairs of words are. In machine learning terms, this implies that the brain stores latent representations.
  
  The different properties of an object are stored in different areas in the brain. For example when we recall a seagull for example, the visual area gets activated with an image of the bird while the sound areas are activated with its call.
Semantic memory for objects that can be visualized is stored differently and in a different part of the neo-cortex  according to the sensory-functional theory. This says that information about objects in semantic memory is organized in terms of distinction between sensory properties (visual, auditory, taste, tactile) and functional properties or non-perceptual properties (what an object does or what is used for). Using a process which has not been explained yet by traditional neuroscience, the brain manages to integrate all the different types of information associated with an object rapidly and automatically when we think about any given concept (with the IM-LEPP2 model we present a theory for how this can be done).

  In addition to object level information, semantic memory is also thought to store knowledge of schemas and one such type of sechema is called a script. For example the sequence of events that happens when we go out to eat at a restaurant (entering, giving reservation name, ordering drinks, discussing the menu etc) form a schema. Schemas help us in forming expectation, and if they are violated then we take action.

  Patients suffering from semantic dementia have severe problems accessing the meaning of words but often retain access to script knowledge, which implies that semantic and script information is stored in different parts of the brain, with the former being associated with the anterior temporal region of the brain and the latter with the prefrontal cortex.

- **Memory Recall:** Memories are recalled by means of cues or queries. In the case of episodic memory, these can be in the form of time or place for the event, as well as various retrieval cues that were associated with the event at the time of occurrence (also called keys in machine learning terms). Sometimes the memory is present but we are not able to access it due to lack of appropriate cues to activate it. In general, the more cues associated with a memory, the easier it is to recall it. Any aspect of of the content of memory can serve as a reminder that could access the experience, this is known as content addressability. The power of a cue depends upon the attention given to it during the retrieval process.

  Memories have activation levels, which determines how accessible an episode is in memory.  An episode's activation level increases when we perceive something associated with it, or when we think of it directly. The activation persists for some time even after the attention has been removed. If there are multiple cues present, then the activation levels for particular episodes additively increases in proportion to the individual cues. For a cue to be useful, it needs to be present at the encoding, and encoded with the desired episode. Memories with higher activation are easier to recall.

  We are not constantly bombarded by memories, we have to be in the right frame of mind to recollect the past and this is mediated by the Executive Controller. We are aware of episodic memories while they are being recalled. However there is also the case that memories can influence us without an associated recall, so that we are unaware of the connection, this is called implicit memory. 

- **Segmentation of Event Sequences into Episodes** Even though the information coming in through the senses happens in a continuous stream, our memory is organized in the form of distinct episodes which are chunks of subjective experience that have a beginning and an end. The brain uses the episode that is currently happening as the principal context while events from the recent past are rapidly forgotten which unburdens the mind  from potentially obsolete working memory representations. Context shifts from an episode to the next can be caused by changes in narrative (while reading or listening), spatial (usually caused due to motion, for example when we step into a new room) or other perceptual shifts. If there are items that appear on both sides of an episode boundary, their sequential binding is reduced, thus leading to the phenomenon of people forgetting what they came for when they step into a new room.

  [Zacks et.al, 2007](https://bpb-us-e2.wpmucdn.com/sites.wustl.edu/dist/e/952/files/2017/09/zackspsychbull07-sbm4za.pdf) proposed a theory for segmentation which they called Event Segmentation Theory or EST (episodes are called events in their paper). It states that episode boundaries are created when the sensory pipelines prediction differs significantly from the ground truth evidence coming the sensory inputs. They also proposed the idea of an **Event Model** whose output is used to guide the prediction module at the sensory level. This output stays constant during a single episode, thus guiding all the sensory predictions with a stable baseline. The change in the event model output at the episode boundary clears the old context, thus leading to the effect that was mentioned earlier of abrupt change in our cognition when moving to a new room. They also proposed that the predictions of the event model are governed by a still higher level predictive model
which they called a **event schemata** in their paper. Event schemata contain previously learned information about the sequential structure of the event model.
At the times when the sensory level predictions differ significantly from the input data, a new episode is initiated and at the same time the event model gets updated.
In general there can be several levels in this hierarchy, with the output of the event schemata controlled by its own model operating at higher level, which in turn gets updated with the information coming in through the event sequence. The latent sequence at all these levels can be segmented into episodes with the segmentation becomes progressively finer as we proceed from higher levels to lower levels.
Zacks et.al. also proposed that the perceptual information from event boundaries is preferentially accessible in LTM, thus making them an attractive target for the associative recall process.

### Episodic Memory in the Hippocampus 

**How the brain stores episodes.** The hippocampus is the main site of fast, one-shot learning in the brain: a single experience is enough to lay down a trace. A long-standing account, the hippocampal indexing theory (Teyler and DiScenna, 1986), holds that the hippocampus does not store the content of an experience itself. It stores an index, a pattern that binds together the distributed neocortical patterns that represent the content (the sights, sounds and meanings), so that reactivating part of the index can reactivate the rest. Summerfield and Stachenfeld (2026) express the same idea in machine-learning terms: the hippocampus holds the keys and the neocortex the values of an associative memory. Retrieval is content-addressable. A partial cue reinstates the full episode by pattern completion, and the more cues that match, the more likely recall succeeds. To keep similar episodes from interfering, the input to the hippocampus is thought to be sparsified, a process known as pattern separation [verify: Yassa and Stark, 2011].

The hippocampus does not work alone, and it does not learn structure from scratch each time. The entorhinal cortex supplies grid-like codes that act as a positional scaffold for memories, and the Tolman-Eichenbaum machine (Whittington et al., 2020) shows how such a structural code can be learned separately from sensory content and then bound to it, so that the same structure generalizes across new situations. Broader schematic knowledge, the learned regularities of how events usually unfold, is held in neocortex (Zacks et al., 2007, call these event schemata and place them in semantic memory, implemented by permanent synaptic changes). Prior schemas speed up the learning of consistent new information [verify: Tse et al., 2007; van Kesteren et al., 2012]. Over time, and especially during sleep, episodes are replayed and gradually consolidated into the neocortex, with replay prioritizing memories that are novel, salient or weakly encoded (Summerfield and Stachenfeld, 2026). Finally, the hippocampus attaches a time and place stamp to each episode, which allows recall to be cued by when and where an event happened (Tulving, 1972).

## The IM-LEPP2 Model

The IM-LEPP2 model adopts Baddeley's memory framework described in the previous section, with its division into working memory, episodic memory and semantic memory, as well as the event segmentation theory of Zacks et.al. It has six sub-components: (1) a module for visual processing, (2) a module for language processing, (3) a module in the central ATL hub that integrates the visual/sensory and language signals, (4) a module for episodic memory, (5) a module for higher level cognitive processing, which operates at the episode level and above, and (6) the executive controller. Broadly speaking, the functions of the model are divided among the following areas:

- **Predictive processing pipelines.** These modules implement the inference, prediction and generation functions of the predictive processing algorithm, and in the brain they are thought to reside in the neo-cortical columns of the cortex. Each pipeline builds a predictive model of its input, which can be sensory data, as in the case of vision, hearing, smell, taste and touch, or the output of the pipeline below it, so that the pipelines can be arranged in a hierarchy in which each level models the outputs of the levels below it. We saw one example of this in [paper 2](https://subirvarma.github.io/GeneralCognitics/2026/08/07/statmech5.html), where language was modeled as a word level pipeline operating on top of a phoneme level pipeline. This idea is extended in this paper to even higher levels, resulting in models at the episode and schema levels that have been hypothesized by cognitive scientists. The parameters of the pipelines serve as the equivalent of semantic memory in Baddeley's framework.
- **Multi-sensory integration.** In the brain these functions are thought to reside in the temporal regions. The central hub receives inputs from the sensory and language pipelines and integrates them into amodal representations, which are the counterpart of working memory in Baddeley's model. This representation is fed back into the sensory and language modules, where it influences their predictions, and it is also periodically aggregated into episodes that are stored in episodic memory. Episodes that are recalled from memory are held in the hub, alongside the current episode, in a set of episodic buffers, which are the counterpart of the episodic buffer in Baddeley's model.
- **Episodic memory.** Episodic memory constitutes the non-parametric part of the memory architecture of the brain, and it is capable of storing sequences of working memory representations quickly, even after a single exposure to them. In the brain it is thought to be implemented by a combination of the hippocampus and the cortex, with the hippocampus storing the keys to the episodic sequences and the cortex storing the actual content.

**Terminology.** Before describing the model in detail we fix the terminology that is used in the rest of the paper. An event is a single latent state that is emitted by a pipeline at some level of the hierarchy, for example one of the amodal latents in the central hub, and an episode is a sequence of such events that lies between two successive episode boundaries. A boundary occurs when the surprisal in one of the pipelines exceeds an adaptive threshold, defined relative to the recent mean and variance of that surprisal so that it does not fire when the error is uniformly high, and it is the episodes, rather than the individual events, that are stored in episodic memory. The same definitions apply at every level, so that an event at one level is the summary of an episode at the level below it, which is how finer episodes come to be nested within coarser ones. Our usage differs from that of Zacks et.al., who use the word event for what we call an episode. The output of the episode level pipeline plays the role of their event model. It is held constant for the duration of an episode and is updated only when a boundary occurs, which is the counterpart of the gating mechanism in their theory, so that between boundaries it serves as a stable additional conditioning variable for the prediction modules in the vision and language hubs. The learned parameters of the energy function of this pipeline capture the typical sequential structure of episodes, and they are the counterpart of the event schemata, which Zacks et.al. place in semantic memory.

![](https://subirvarma.github.io/GeneralCognitics/images/stat227.png) 

Figure 2: The IM-LEPP2 Model
 
The IM-LEPP2 model, as shown in figure 2, functions as follows:

- **Sensory and Language Pipelines.** Data coming in through the sensory organs, as well as language related input data, are processed using inference, prediction, generation pipelines. In each of these pipelines, the input data is converted into latent representations using the inference moduke. This is followed by prediction of the next latent state using an energy based predictor, followed by generation of the next precept by the generation module. The generated data is compared to the next input, and the difference drives the next inference operation, and the cycle continues.
- **Integration in the central hub.** There is a central ATL type hub at level 1 that integrates the signals coming in from the vision and language hubs into an amodal working memory representation, through the two connections labeled 1) in the figure. These connections are bi-directional, so that not only do the spoke hubs influence the representation in the central hub, but they in turn are influenced by the information coming from the central hub. The reverse connection also enables the language hub state to be influenced by the vision hub state, and vice versa.
- **Segmentation and storage.** The representation in the central hub is split into episodes, which are sequences of amodal latent representations, using the surprisal information from the prediction modules in the vision and language hubs. An episode is written to episodic memory through the connection labeled 4) in the figure when it ends, that is, when the next boundary occurs, which is consistent with the observation of Baldassano et.al. that hippocampal activity at the end of a cortical event predicts the later reinstatement of the event that has just concluded. The memory is organized in levels, and each level has its own store and its own keys. At the lowest level the stored item is the sequence of amodal latents of the episode, together with a key that is computed from the same sequence by a learned encoder, so that the key lives at the same level as the latents themselves. At the next level the stored item is the sequence of events emitted by the episode level pipeline, each of which is the summary of an episode at the level below and also points to it.
- **The episode level module.** This module receives its input from the central hub through the connection marked 2), and it is responsible for building the predictive processing pipelines that operate at the episode level and above, and thus represents the part of vision or language evolution that stays stable during the course of a single episode. The output of this module serves as an additional conditioning variable that influences the prediction modules in the vision and language hubs, through the two connections marked 3).
- **Recall.** All recalls from episodic memory are triggered by the executive controller, which also chooses the level at which to query. A recall at the lowest level is cued by applying the same encoder to the partial sequence of the current episode, which gives access to specific content. A recall at the next level uses the most recent event of the episode level pipeline, which is already available as a query in the same space as the keys of that level and is freshest when an episode has just ended, and it gives access to the gist of similar situations that can then be expanded, through the pointers, into the full episodes below. In both cases a nearest neighbor (kNN) search is used, and it results in the transfer of one or more episodes from episodic memory into the sensory pipelines, such as the vision module, through the connection labeled 5), where they are transformed into sensory representations. The recalled episode is not sent to the word level pipeline. These representations are routed to the central hub, where they occupy one of the episodic buffers. There are up to six episodic buffers in the central hub, one of which contains the current unfinished episode, while the others contain episodes recalled from memory. The language module uses the contents of one or more of these buffers to condition its next word prediction module. In addition, a recalled sequence can condition the language module directly without being played through the sensory pipelines, which models memory that influences us without being consciously recalled, and this indicated by the connection labeled 6). The details of how the encoders are trained are described in Section 7.
- **The executive controller.** The executive controller provides overall supervision of the system. Among other tasks it decides when to recall from episodic memory and at which level, and where to focus attention at any one time, for example on an object in the visual field, on the generation of the next word, or on sequences recalled from episodic memory. It has other functions that have to do with planning and similar tasks that are not modeled here.

More detailed descriptions of the various modules follow.+

### The Language Module

The IM-LEPP2 language model consists of a lower level pipeline that operates on phonemes or characters and a higher level pipeline that operates on words, with the hierarchy being in time rather than in space, as was the case for the visual system. In the following we first describe the pipeline for characters, then the pipeline for words together with the variables that condition its predictions, then the feedback loop between the two levels, and finally the way in which the module carries out thinking or reasoning. The notation that is used is summarized in the table below.

| Symbol | Meaning | Index |
|---|---|---|
| $ch_n$, $z_n$, $x_{n+1}$, $y_{n+1}$ | character, character level latent, predicted latent, generated character | $n$ counts characters |
| $xx_m$, $zz_m$, $yy_m$ | predicted, inferred and generated word level latents | $m$ counts words |
| $zzz_t$ | amodal latent in the central hub | $t$ counts hub updates, which occur at a new word or a new scene |
| $z1^{EV}$ | state of the episode level pipeline, the summary of an episode that has ended | updated at an episode boundary |
| $y1^{EV}$ | prediction generated by the episode level pipeline, which conditions the word and vision pipelines | constant during an episode |

![](https://subirvarma.github.io/GeneralCognitics/images/stat213.png) 

Figure 3: Predictive Processing Pipeline for Next Character Prediction

**The character level pipeline.** We describe the case of characters, as encountered in reading, and the case of phonemes, which arise from audio input, is analogous. The discrete character sequence is sent into the predictive processing pipeline shown in Figure 4 [figure], which creates a latent representation $z_n$ for each character using the predictive coding function $q_\phi$. The next latent representation is then predicted using an energy based model, $x_{n+1} = \arg\min_x E_{CH}(x; z_n, yy_m)$. Note that this prediction is conditioned not just on the previous character level latent $z_n$, but also on a latent representation $yy_m$ for the $m^{th}$ word whose characters are being generated, which comes from the word level pipeline. The computation of $yy_m$ is explained below. Next $x_{n+1}$ is converted into a character by the predictive coding function $g_\psi$, and the generated character $y_{n+1} = g_\psi(x_{n+1})$ is compared with the actual next character $ch_{n+1}$. The error that results from this comparison is used to estimate the next representation $z_{n+1}$.

The system is able to detect the end of a word by tracking the difference between the predicted latent state $x_{n+1}$ and the actual latent state $z_{n+1}$. If this difference exceeds an adaptive threshold, defined relative to the recent mean and variance of the difference, then the model assumes that the previous character $ch_n$ occurred at the end of a word, namely the $m^{th}$ word $w_m$, and the representation $z_n$ is sent over to the word level pipeline. In languages that use spaces, the empty space at the end of a word is an additional cue, however some languages, such as Chinese and Old Latin, do not use spaces (see Saenger 1997), and the mechanism described here is more general and also works for auditory signals.

![](https://subirvarma.github.io/GeneralCognitics/images/stat226.png) 

Figure 4: Predictive Processing Pipeline for Next Word Prediction

**The word level pipeline.** The predictive coding pipeline at the word level, shown in Figure 5 [figure], uses the latent state $z_n$ from the character pipeline as the ground truth that represents the $m^{th}$ word. Note that the word level subscript $m$ is not the same as the character level subscript $n$. In the terminology of the previous section, $z_n$ is the event with which the character pipeline summarizes the characters of the word. The word pipeline creates the latent word representation $zz_m = q_\phi(xx_m, z_n)$ by modifying its predicted representation $xx_m$, and $zz_m$ is then sent to the central ATL hub, where it is modified by the vision data to give the latent $zzz_t$. For example, if the current image is that of an apple, then this is reflected in $zzz_t$.

The prediction of the next word latent $xx_{m+1}$ can be influenced by the following conditioning variables:

1. **The current state $zz_m$ of the word pipeline.** This captures the recurrent thought state.
2. **The current state $zzz_t$ of the central hub.** This takes vision and the other modalities into account and is short term in nature, corresponding to working memory in Baddeley's model. It is the latest element of the current episode.
3. **The contents $(zzz_a, \dots, zzz_b)$ of one or more of the episodic buffers of the central hub.** These hold the current episode and any episodes recalled from memory. The prediction module focuses its attention on specific parts of these sequences when computing the energy function value, which allows it to select the parts that are relevant to the next word. Under conscious recall, the recalled episode reaches the buffer after being played through the sensory pipelines, as described in the previous section. The recalled episode is never sent to the word level pipeline, so that the state $zz_m$ is not disturbed by the replay. There can also be non-conscious memory recall, which is modeled by routing the content of the retrieved episode directly to the prediction module without a replay.
4. **The output $y1^{EV}$ of the episode level pipeline.** This variable is the prediction generated by the episode level pipeline, in the same way that the word pipeline sends the prediction $yy_m$ down to the character pipeline, and it captures the longer term regularities of the episode that is currently in progress. It is held constant until the next episode boundary.

Items 1, 2 and 4 enter the energy function directly, while item 3 enters through cross-attention, as described in the model of the energy function in Section 7.

The executive controller decides whether the current state, the current episode, one of the recalled episodes, or a combination of these should be used as context. In the case of conscious recall, the model assumes that the executive controller pauses the generation of the next word until the recalled episode has been played through the sensory pipelines, which happens at a faster rate than the rate at which the episode was recorded, and its result has been placed in an episodic buffer. No pause is needed for non-conscious recall.

**The feedback loop between the levels.** The context information is fed into the energy based prediction module, $xx_{m+1} = \arg\min_x E_W(x; \text{context})$, which gives the prediction for the next word latent. This is used to generate the word latent $yy_{m+1} = g_\psi(xx_{m+1})$, and this value is fed back into the character level pipeline of Figure 4, where it influences the prediction of the next character $x_{n+2}$ through the energy function $E_{CH}(x; z_{n+1}, yy_{m+1})$. This prediction is in turn modified by the characters of the next word as they are read. When the last character of that word is encountered, the latent representation at that time, $z_{n+k}$, where $k$ is the number of characters in the word just read, is fed back into the word level model to correct its prediction, through $zz_{m+1} = q_\phi(xx_{m+1}, z_{n+k})$, and this closes the word level prediction loop. For the case in which we are generating characters, that is, writing, this feedback loop is still active, and it serves as a verification of whether the word that was generated at the character level matches the word that the word level pipeline meant to generate.

**Thinking and reasoning.** The proposed system carries out thinking or reasoning at two levels: (1) through the multistage process by which the energy $E_W$ settles to a minimum value in the prediction module, and (2) through multiple invocations of the prediction module, each time with a new context vector. An invocation does not have to result in the emission of a word, so that the module can carry out several invocations in latent space before a word is generated. When no word is emitted this process happens entirely in latent space, and the representation $zz_m$ serves as a hidden latent state that changes recursively over time in response to new sensory data and to episodic memory recalls.

This model does not look like the Transformer model at first glance, but both are based on the same two operations, which are compared in detail in Section 4. The first is non-parametric memory access to create a context. IM-LEPP2 uses the contents of its buffers, while Transformers use the entirety of their past generations, and selecting specific episodes reduces the amount of processing, since the quadratic cost of self attention is then incurred only over the length of an episode and not over the whole history. The second is prediction using parametric memory. IM-LEPP2 minimizes an energy function by gradient optimization, using a number of steps that can be adjusted to the difficulty of the prediction, while Transformers use a feed-forward network, and the scalar value of the energy can serve as a signal of how well the prediction has settled.

### The Vision Module

![](https://subirvarma.github.io/GeneralCognitics/images/stat218.png) 

Figure 5: The vision hub with the addition of a pipeline for memory recall

The vision module largely retains the structure described in the previous paper and is organized around a vision hub, as shown in the above figure. It has a two level structure. The central vision hub at level 2 integrates information coming from several simultaneously active level 3 predictive processing vision pipelines, which consist of one pipeline for each of the objects in the scene and an always-on pipeline for the scene itself. The representation of each of these pipelines evolves asynchronously in time, and the level 2 hub integrates the latest information from each of them and sends it up to the central level 1 hub. The scene pipeline always receives sensory data, while the executive controller focuses on one of the objects in the scene, so that the pipeline of that object receives the attended sensory data. The object level pipelines come and go depending upon the objects that are currently in the field of vision. We have also added a new pipeline for the input that comes from episodic memory recall, which is described at the end of this section and which is activated when the executive controller decides to focus on memory.

![](https://subirvarma.github.io/GeneralCognitics/images/stat224.png) 

Figure 6: Vision Pipeline for Object and Scene Inputs

The per-object level 3 predictive processing vision pipelines operate according to the inference-prediction-generation framework that was used for the LEPP model in paper 1. The system state that results from the inference module in a pipeline is sent to the level 2 vision hub for integration with the states of the other pipelines. This combined representation in turn gets integrated with the representations from the other sensory modalities and language in the multimodal level 1 hub. The integrated level 1 representation is fed back to the prediction module in the level 3 pipelines, and the result is used to generate the next percept. By virtue of this architecture, these percepts take into account all of the other objects that are in the scene, as well as memory recall and the other modalities.

The pipelines operate in discrete steps, since the inference, prediction and generation modules have to run to completion before the next piece of visual data is processed, and this gives a natural discretization of the visual input. This is in keeping with the proposal that visual perception is sampled in cycles that are tied to brain rhythms (VanRullen 2016), although the proposal is still debated. Since the number of gradient steps in the prediction module is variable, the interval between successive samples adapts to the difficulty of the scene. Note that the vision hub sends a new update to the central hub at every step of the scene pipeline. An alternative choice would be to send an update only when the surprisal in the scene pipeline exceeds an adaptive threshold, which is lower than the threshold for an episode boundary, we will leave this for further investigation.

We have also added a new conditioning latent vector $y1^{EV}$, called the episode vector, to the scene level pipeline. It represents the prediction coming from the episode level predictive processing pipeline, which is described below, its state remains fixed for the duration of an episode, and it plays the role of the event model of Zacks et.al. When the sequence of episodes follows a certain pattern, for example the sequence of things that we expect to happen when we go to a restaurant, then this pattern is captured by the predictions of the episode level pipeline.

![](https://subirvarma.github.io/GeneralCognitics/images/stat225.png) 

Figure 7: Vision Pipeline for Episodic Memory Input

The new pipeline for episodic memory recall handles the sequence $zzz_t$ that comes from episodic memory, where it is used to condition the prediction module. This replay pipeline is an instance of the vision pipeline, with the same parameters as the object and scene pipelines but with its own recurrent state, so that the replay does not disturb the state of the pipelines that track the current scene. Since there is no sensory data to compare with, there is no inference module, and the predicted output $x_n$ is routed directly to the level 2 vision hub in place of an inferred state, and from there to the central hub, where it combines with data from the other modules and is placed in one of the episodic buffers. The output of the prediction module is also fed into the generation module, and this results in the phenomenon of playing back an event from our memory. The same arrangement applies to any other sensory modality that is modeled. The word level pipeline is not driven by the replay, and the generation of the next word is paused while the replay is running, as described in the section on the language module. The executive controller decides whether to focus attention on the memory pipeline or on one of the other pipelines, and while the replay is running, sensory data is no longer sent to the other pipelines, which accounts for the fact that when we are reminiscing we often lose track of what is happening in our vicinity.

The sequence that arrives in the episodic buffer is a regenerated version of the recalled episode and is therefore not identical to the stored memory, which captures the fact that the process of recall changes the contents of a memory as it is experienced. We leave open the question of whether the regenerated sequence is written back into episodic memory. One possibility is that it is written as a separate copy that leaves the original unchanged, which would be in keeping with the multiple trace theory of Nadel and Moscovitch, in which every reactivation creates a new trace. The alternative is that it modifies the original trace, as suggested by the reconsolidation literature (Nader et.al.). The experimental evidence does not settle this question.

### Episode Level Model

The predictive processing pipelines at the sensory and word levels base their predictions for the next piece of data on their working memory state, as captured by the variables $zz_m$ and $zzz_t$. However, these variables mainly reflect the immediate history of perhaps the last few inputs and may decay as time goes on. Our cognitive processes are also dependent on factors that stay present during the course of an episode. For example, when we go to a restaurant we expect certain episodes to occur in a sequence, such as driving to the restaurant, getting seated and ordering food, and the visit itself is an episode at the next level up. The same goes for other activities, such as reading a story and expecting things to evolve in a way that is typical of the genre. This aspect of cognition was first pointed out by Bartlett (1932) in some pioneering studies, and he referred to expectations at the episodic level as a schema. The idea was used by Zacks et.al. in their event perception model, in which they proposed that events, which we call episodes, are hierarchically arranged, with the outputs of higher level episodes used to condition the generation at lower levels.

![](https://subirvarma.github.io/GeneralCognitics/images/stat222.png) 

Figure 8: Episode Level Predictive Model

We capture these ideas in IM-LEPP2 by adding a predictive processing pipeline that makes predictions at the level of episodes, as shown in the above figure. The pipelines that work at the sensory level build a predictive model based on real world data, which for vision is a model of how the world evolves with time. The same idea can be carried forward in a hierarchical fashion, so that a higher level pipeline models the episodes of a lower level pipeline, and in turn the predictions of the higher level pipeline are used to condition the predictions of the lower level pipeline. We have already used this structure in the language model, when connecting the predictions at the character or phoneme level to the higher level predictions at the word level. We can consider these higher level models as models for levels of understanding, so that the system is able to make better predictions at the lower levels on the basis of its higher level understanding of the data.

The episode level model is a predictive processing pipeline, and it works as follows:

- **Input.** The input to the pipeline is amodal data from the ATL hub. The sequence $zzz_t$ of working memory representations at the hub is split into episodes using the information that comes in from the sensory and language pipelines. A boundary occurs when the surprisal in one of these pipelines exceeds an adaptive threshold, defined relative to the recent mean and variance of that surprisal, and [the surprisals of the individual pipelines are normalized by their own statistics and the largest of them is compared with the threshold]. The boundary is detected on the first event of the new episode, and the previous episode is then complete.
- **The summary of an episode.** Assume that an episode is given by the sequence $(zzz_t, \dots, zzz_{t+k})$, that is, the sequence up to the last event before the boundary. Since information accumulates as the sequence index increases, we assume that the last element $zzz_{t+k}$ contains a snapshot of the entire episode. It serves as the ground truth for the episode, and it is fed as input into the episode level pipeline, as shown in the figure. A recurrent state weights recent content more heavily, so whether the last event, or a summary that is pooled over the whole episode, works better is an empirical question.
- **Update and prediction.** Let $j$ index the episodes. At the end of episode $j$ the summary is used by the inference function $q_\phi$ to give the state $z1^{EV}_j$, which is a higher level representation of the episode. The energy function $E_{EV}$ then predicts the summary of the next episode, $x1^_{j+1}^{EV}$, which represents the expectation about that episode. When episode $j+1$ ends, this prediction is checked against its actual summary, and the error serves as the training signal for $E_{EV}$, in the same way as for the other pipelines (see Section 7). Between boundaries the pipeline receives no input, which is the counterpart of the gating mechanism in the theory of Zacks et.al., so that its output stays constant for the duration of an episode.
- **Output.** The generation function $g_\psi$ produces $y1_{j+1}^{EV} = g_\psi(x1_{j+1}^{EV})$, and this output is held constant during episode $j+1$ and used to condition the prediction modules in the sensory and language pipelines. Hence when predicting the next scene in the vision pipeline, for example, the predictor has the advantage of knowing, through the parameters of $E_{EV}$, how similar episodes evolved in the past, which captures the main idea behind Bartlett's schema theory. In the terminology of this paper, the knowledge of how episodes typically unfold is held in the parameters of $E_{EV}$, which are the counterpart of the schema, while $y1^{EV}$ is the instantiated expectation for the episode in progress, and it plays the role of the event model.

Two points deserve comment. The first is that the prediction $y1^{EV}$ conditions the pipelines whose states form the summary that is used to check it, so that the expectation can influence the evidence that is used to test it, as in any hierarchical predictive coding scheme. The lower level pipelines continue to be corrected by the actual sensory data, which anchors the system. The second is that this pipeline is updated only once per episode, so that it receives far fewer training updates per sequence than the pipelines below it, and it requires correspondingly long training sequences.

The structure of this model can be extended to higher level pipelines in a straightforward manner, with the predictions from the pipeline at level $N+1$ used to condition the predictions at level $N$, and the summary of an episode at level $N$ serving as the ground truth for level $N+1$. We assume that the boundaries at a higher level are nested within those of the level below, so that a boundary at level $N+1$ occurs only when there is a boundary at level $N$, although empirical studies suggest that the hierarchy in the brain may be only partially nested. The episode level states also play a role in episodic memory, which is described in the next section.

### Episodic Memory Module

Episodic memory is the non-parametric part of the memory architecture of IM-LEPP2. It stores episodes after a single exposure, since writing to it requires no gradient steps, and it returns them when they are cued by a query. The stream of states in the central hub is split into episodes using the surprisal values in the predictive processing pipelines, as described in the previous sections, and an episode is written to memory when it ends, which is consistent with the finding of [Baldassano et.al. 2017](https://doi.org/10.1016/j.neuron.2017.06.041) that hippocampal activity at the end of a cortical event predicts the later reinstatement of that event. The hippocampus also attaches a time and place stamp to the stored sequences, which is not modeled here, and as a result recall in the model is cued by content alone.

![](https://subirvarma.github.io/GeneralCognitics/images/stat220.png) 

Figure 9: Organization of 2-level episodic memory

**Organization of the memory.** Memories are stored in a hierarchical fashion, as shown in the figure above. In the two level case, the states $z1^{EV}$ of the episode level pipeline form the upper level of the memory, and each of them is associated with a sequence of states $(zzz_t, \dots, zzz_{t+k})$ at the event level, which we will call a level 1 episode. The sequence that is associated with a given $z1^{EV}$ is the one that follows the occurrence of that state, so that the memory records what happened next, in addition to what happened. Since the following episode is not known until it has ended, the entry for $z1^{EV}_j$ is completed when episode $j+1$ is written, at which point the level 1 sequence of that episode is stored along with its keys and linked to $z1^{EV}_j$. In the three level case shown in the next figure, the sequence of $z1^{EV}$ states is itself split into episodes using their surprisal values, which we call level 2 episodes, and this results in a next level representation $z2^{EV}$ that is associated with a sequence of level 2 states in the same manner. We will focus on the two level case in the rest of this section.

![](https://subirvarma.github.io/GeneralCognitics/images/stat221.png) 

Figure 10: Organization of 3-level episodic memory

**Choice of keys.** There are several ways in which the keys of an episode can be chosen, and we describe three of them in increasing order of complexity. In all of them the keys are states that the model computes anyway, so that no separate encoder has to be trained for retrieval, and the keys live at the same level of the hierarchy as the queries.

(a) The simplest scheme is to use the last element of the episode, $zzz_{final}$, as the key. This is justified by the fact that the states in the central hub are cumulative representations, so that the last state is a snapshot of the entire episode. However a recurrent state weights recent content more heavily than older content, and how well the last state represents the whole episode is an empirical question.

(b) An episode can have more than one key, with a representative subset of the states $zzz$ used as keys. A natural choice for this subset is the states that occur at points where the surprisal in the sensory or language pipelines exceeds a threshold, since these are the moments that stand out within the episode. A similar idea is used in [InfLLM](https://arxiv.org/abs/2402.04617), where each block of past tokens is represented in memory by a few representative tokens and not by a single pooled vector, and where the authors found that this worked better than averaging the key vectors of the block. The memory of [EM-LLM](https://arxiv.org/abs/2407.09450), which builds on InfLLM, also segments the token stream into events using surprise and retrieves events by matching against representative tokens.

(c) A hierarchical scheme uses the state $z1^{EV}_j$ as the top level key. Matching against these keys, using the corresponding $z1^{EV}$ value of the ongoing episode, gives a set of stored $z1^{EV}$ states, each of which can have its own lower level keys chosen according to scheme (a) or (b). This is a coarse to fine search, in which the gist of a situation is matched first and the content of the sequence is matched next.

The separation between the keys and the stored sequences follows the hippocampal indexing theory of [Teyler and Rudy 2007](https://doi.org/10.1002/hipo.20350), in which the hippocampus stores an index and the content resides in the neocortex, so that a partial cue that activates the index can reactivate the entire episode.

**Two types of recall.** We propose two types of recall from the memory, which differ in the way they are triggered and in the way the recalled sequence is used.

*Type 1 recall* is non-conscious, and is associated with the arrows marked 5 and 6 in Figure 2. It is triggered at the end of every level 1 episode, and the episode level pipeline responds by computing the new state $z1_j^{EV}$ and the prediction $x1_{j+1}^{EV}$ for the next episode. The state $z1_j^{EV}$ is used as a query into the episodic memory at level 2, with the stored states $z1^{EV}$ used as keys. The retrieval uses a nearest neighbor (kNN) search and results in M vectors $[z1_{a_1}^{EV}, \dots, z1_{a_M}^{EV}]$ ordered by decreasing level of match. We assume that only the top match $z1_{a_1}^{EV}$ is used, together with its associated level 1 sequence of states, which is the sequence that followed the matching state when it occurred in the past. This sequence is fed into the language and sensory modules, along with $y1_{j+1}^{EV}$, as a conditioning sequence for the prediction modules, using attention, and it is maintained for the entire duration of the next level 1 episode. Since the sequence is retrieved with the state that has just occurred, and not with the prediction of the episode level pipeline, it provides an estimate of what comes next that does not depend on $E_{EV}$, so that the specific instance in memory complements the generalization that is held in the parameters. This also resembles the anticipatory reinstatement found by Baldassano et.al., in which subjects who had a memory of a narrative were ahead of those who did not in the event patterns of the angular gyrus and the posterior medial cortex. The retrieved sequence is not replayed through the sensory pipelines, it does not occupy an episodic buffer, and the generation of words is not paused.

*Type 2 recall* is conscious, and is associated with the arrow marked 5 in Figure 2. The details of how it works were described in the previous sections, with the retrieved sequence replayed through the sensory pipelines, integrated in the central hub and placed in an episodic buffer, while the word level pipeline is not driven by the replay and the generation of the next word is paused until the replay is complete. The part that was missing is the identification of the query, and we propose that, unlike Type 1 recalls, Type 2 recalls can happen at any point inside an ongoing level 1 episode, whenever the executive controller decides to recall. If the request is made at index $a$ of the ongoing episode, then the state $zzz_a$ is used as the query, or $z1^{EV}$ in the hierarchical case. With the key scheme (b) the query is compared with stored states of the same kind, and with scheme (a) the query is a state from the middle of an episode while the key is the state at the end of a complete one, which is a mismatch that grows with the distance between the two positions. Whether the cumulative nature of the states is sufficient to make this work is again an empirical question.

**Simplifications.** The model does not include the time and place stamp, and it does not model pattern separation, so that two similar episodes, such as two visits to the same restaurant, will have keys that are close to each other, and the top match may not be the one that was intended. The use of only the top match, and the question of whether a regenerated sequence is written back to memory or replaces the original, were left open, and the training of the prediction modules to make use of the retrieved sequences is described in Section 7.

## Episodic Memory in the Hippocampus and in IM-LEPP2

**How the brain stores episodes.** The hippocampus is the main site of fast, one-shot learning in the brain: a single experience is enough to lay down a trace. A long-standing account, the hippocampal indexing theory (Teyler and DiScenna, 1986, updated in Teyler and Rudy, 2007), holds that the hippocampus does not store the content of an experience itself. It stores an index, a pattern that binds together the distributed neocortical patterns that represent the content (the sights, sounds and meanings), so that reactivating part of the index can reactivate the rest. Summerfield and Stachenfeld (2026) express the same idea in machine-learning terms: the hippocampus holds the keys and the neocortex the values of an associative memory. Retrieval is content-addressable. A partial cue reinstates the full episode by pattern completion, and the more cues that match, the more likely recall succeeds. Since the large overlapping patterns of neocortical activity converge onto a much smaller set of hippocampal neurons, the index is also able to keep similar episodes apart, a property known as pattern separation (Teyler and Rudy, 2007).

The unit that is stored appears to be the event. In the study of narrative perception by Baldassano et.al. (2017), hippocampal activity at the end of a cortical event predicted how strongly that event was reinstated in high level cortical regions when the subjects later recalled it, and subjects who already had a memory of a narrative showed anticipatory reinstatement of upcoming events while listening to it. The authors also point out that the hippocampus is connected to cortical regions that operate at different timescales, which raises the possibility that event memories are stored at multiple temporal resolutions.

The hippocampus does not work alone, and it does not learn structure from scratch each time. The entorhinal cortex supplies grid-like codes that act as a positional scaffold for memories, and the Tolman-Eichenbaum machine (Whittington et al., 2020) shows how such a structural code can be learned separately from sensory content and then bound to it, so that the same structure generalizes across new situations. Broader schematic knowledge, the learned regularities of how events usually unfold, is held in neocortex (Zacks et al., 2007, call these event schemata and place them in semantic memory, implemented by permanent synaptic changes). Prior schemas speed up the learning of consistent new information [verify: Tse et al., 2007; van Kesteren et al., 2012]. Over time, and especially during sleep, episodes are replayed and gradually consolidated into the neocortex, with replay prioritizing memories that are novel, salient or weakly encoded (Summerfield and Stachenfeld, 2026). Teyler and Rudy (2007) note that repeated reactivation of an index may strengthen the connections among the neocortical patterns themselves, so that retrieval eventually no longer needs to go through the hippocampus. Finally, the hippocampus attaches a time and place stamp to each episode, which allows recall to be cued by when and where an event happened (Tulving, 1972).

**Correspondence with IM-LEPP2.** Table 1 summarizes how these elements map onto the model. The episodic store is a non-parametric memory of segmented sequences that is organized in levels, as described in the previous section. A level 1 episode is the sequence of amodal states $zzz_t$ between two episode boundaries, where the boundaries are detected by adaptive thresholds on the surprisal in the pipelines, following Event Segmentation Theory (Zacks et al., 2007). At level 2 the stored items are the states $z1^{EV}$ of the episode level pipeline, each of which points to the level 1 episode that followed it. An episode is written to the store when it ends, as in the data of Baldassano et.al., and writing requires no gradient step, which models one-shot learning.

The keys of the store are states that the model computes anyway, so that no separate encoder has to be trained for retrieval, and they live at the same level of the hierarchy as the queries. Three schemes are considered: the last state of the episode, which is a cumulative representation of the whole episode, a set of representative states of the episode, chosen at the points where the surprisal exceeds a threshold, and a hierarchical scheme in which the state $z1^{EV}$ is the coarse key and the lower level keys are used to refine the match. In the language of indexing theory the keys together with their pointers play the role of the hippocampal index, and the stored sequences are the neocortical content. Retrieval is by nearest neighbor match, which implements pattern completion from a partial cue. With representative states or with the hierarchical scheme a partial cue can be matched directly, while with the last state as key a mid-episode query is compared with a snapshot of a complete episode, and this relies on the cumulative nature of the states.

The structural scaffold has no counterpart in the model beyond a positional code applied within each episode. We use relative (rotary) position encodings as a stand-in, and leave learned recurrent position codes of the TEM type as an extension. Schemas correspond to the learned parameters of the energy function $E_{EV}$ of the episode level pipeline, which learns the typical sequence of episodes, while its output $y1^{EV}$, which is held constant during an episode, plays the role of the event model. Neither of them is stored in the episodic memory. The hippocampal store thus holds specific episodes and their keys, while structural and schematic knowledge resides in the weights.

Recall takes the two forms described in the previous section. Type 1 recall is non-conscious and happens automatically at the end of every level 1 episode. It uses the state of the episode that has just ended as a query at level 2 and returns the sequence that followed the best match in the past, and this sequence conditions the prediction modules directly, without regeneration, in the way that a prior memory of a narrative leads to anticipatory reinstatement. Type 2 recall is conscious and is triggered by the executive controller at any point in an ongoing episode, and the stored sequence is replayed through the sensory pipelines and integrated in the ATL before being placed in an episodic buffer. The regenerated sequence may differ from the stored one, which reproduces the reconstructive character of human recall. Whether the regenerated sequence is then written back to memory as a separate copy, as in the multiple trace theory, or modifies the original, as in the reconsolidation literature, is left open since the experimental evidence does not settle it.

Consolidation is modeled as offline training of the energy function and the pipelines on replayed episodes. The target at each position is the next stored element, with that element and everything after it hidden from the model's conditioning, and the replayed episode excluded from retrieval. Otherwise the model could simply copy the target from memory and nothing would be learned in the weights. Episodes are replayed in priority order of surprisal, interleaved with older material to limit interference.

**Simplifications.** We do not model the time and place stamp, so recall is cued only by content. We do not model pattern separation explicitly, so that two similar episodes, such as two visits to the same restaurant, have keys that are close to each other, and since only the top match is used the retrieved episode may not be the intended one. We also do not model the entorhinal scaffold, except through the positional code, and the anatomical division of labor between hippocampal subfields is outside the scope of this paper.

| Brain | IM-LEPP2 |
|---|---|
| Hippocampal index (one-shot binding) | Non-parametric store of keys and pointers to episodes, written when an episode ends, with no gradient step |
| Neocortical content (values) | Stored $zzz_t$ sequences (level 1) and $z1^{EV}$ sequences (level 2) |
| Pattern completion from a partial cue | kNN retrieval, using the model's own states as keys |
| Multiple temporal resolutions (possible) | Separate store and keys at each level of the hierarchy |
| Entorhinal positional scaffold | Within-episode positional code (rotary), with a learned recurrent code as an extension |
| Event schemata (neocortex) | Parameters of the energy function $E_{EV}$ of the episode level pipeline |
| Event model | Output $y1^{EV}$, constant during an episode |
| Event boundaries (EST) | Adaptive surprisal thresholds at each pipeline level |
| Anticipatory reinstatement | Type 1 recall, conditioning the prediction modules |
| Conscious recollection | Type 2 recall, replay through the sensory pipelines into an episodic buffer |
| Reconsolidation | Open: recall stored as a copy or as a modification |
| Sleep replay and consolidation | Offline training on replayed episodes with the target masked |
| Time and place stamp | Not modeled |

*Table 1: Correspondence between the brain's episodic memory system and IM-LEPP2.*

## Misc

- The event sequence is split into episodes based on the surprisal value in the predictive processing pipelines in the vision module. The hippocampus attaches a time and place stamp to the stored sequences which is not modeled here.
- Episodes are recalled from memory by means of an kNN associative match between the current state of the ATL hub and the events in the stored episode. The recalled episode is sent to the 
vision module as described above, where it generates a visual sequence, and this gets sent to the central hub where it gets stored in one of the episodic buffers. The contents of these buffers is used to condition the generation of the next word.
- Note that once an episodic memory is recalled, its representation changes as a result of its journey through the vision and central hubs, thus accounting for the observation that memories change as a result of recall.

The executive controller is one of the new elements in the design, and has the following functions:

- The executive controller decides when to recall items from episodic memory, and these episodes are recalled one at at a time under its control.
- The executive controller is able to control the generation of the next word, by delaying the prediction module until the episodic memory information for the entire episode is available from the ATL hub.
- For the vision sub-system, the executive controller decides which object to focus on at at any one time (so that it receives sensory updates), while the model tracks up to 5-6 objects concurrently.

## Experimental Evidence of IM-LEPP2 Type Episode Level Processing in the Brain

*Neural evidence for event segmentation.** Event segmentation theory was originally supported by behavioral experiments, in which subjects marked the boundaries between events while watching films or reading stories, and [Baldassano et.al. 2017](https://doi.org/10.1016/j.neuron.2017.06.041) were among the first to validate several of its key predictions directly from brain activity recorded during naturalistic narratives. They used fMRI data collected while subjects watched a 50 minute movie and listened to spoken narratives, and fit a hidden markov model (HMM) to the multi-voxel activity patterns in each brain region. The model assumes that the brain moves through a sequence of discrete hidden states, each of which has a distinct activity pattern that is present throughout the event, so that boundaries show up as shifts between stable patterns, without any reliance on human annotation of where the events begin and end. In the terminology of this paper their events are our episodes, and the findings that bear on the IM-LEPP2 model can be summarized as follows.

*Events form a hierarchy of timescales.* Essentially all of the regions that responded consistently to the movie showed event structured activity, however the timescale varied systematically along the cortical hierarchy. Early visual and auditory cortex switched between stable patterns rapidly, while high order regions such as the angular gyrus and the posterior medial cortex held a pattern for over a minute before moving on to the next one. The boundaries were also at least partially nested, since a significant fraction of the boundaries found in a higher region were also present in the regions below it, especially in adjacent levels of the hierarchy, and the match to the scene boundaries marked by human observers was strongest at the top of the hierarchy. This is the structure that we assume in the episode level model, with finer episodes nested within coarser ones, and it is a reminder that the nesting in the brain is only partial, while our design assumes it to be complete.

*High level events are amodal.* The sequence of event patterns in the angular gyrus and the posterior medial cortex was similar when the same story was presented as a movie and as an audio narration, while no such similarity was found in low level auditory cortex, which supports the idea of an amodal representation at the top of the hierarchy that is independent of the sensory channel through which the situation was described. It should be noted that these regions are not the anterior temporal lobe that serves as the model for our central hub, and we therefore take the result as support for the existence of amodal situation representations in general, and not as a statement about a specific brain area.

*Boundaries trigger hippocampal encoding at the end of an event.* Hippocampal activity increased at the boundaries of the long timescale regions, peaking within several timepoints of the boundary, and the strength of this response at the end of an event predicted how strongly the event was reinstated in the angular gyrus and posterior cingulate cortex when the subjects later recalled the movie (r = 0.36 and r = 0.31 respectively). There was no such relationship for hippocampal activity at the start of an event, and the average activity during an event was if anything negatively related to later reinstatement (significantly so in the angular gyrus). The authors therefore conclude that the hippocampal response to a new event is linked to memory for the previous event, and this is the reason why the episodes in IM-LEPP2 are written to episodic memory when they end, and not while they are in progress. They suggest that the hippocampus acts as a comparator, or that the prediction error at the boundary triggers encoding through the dopamine pathway, which is consistent with the use of surprisal as the signal that both ends an episode and triggers its storage.

*Recall reinstates the same sequence of events.* When subjects retold the story, the same sequence of event patterns that was seen during the movie reappeared in the angular gyrus and posterior cingulate cortex, in the same order (which the subjects generally followed) but with different durations, which is consistent with our assumption that a stored sequence of states can be replayed at a rate that is different from the rate at which it was recorded. The reinstatement was found in the high level regions and not in early auditory cortex, however the study did not examine the visual areas, and hence it does not tell us whether sensory areas are also reactivated during recall.

*Memory guides ongoing processing.* Subjects who had already seen the movie and later listened to the narration showed event patterns that were ahead of those in subjects who were hearing the story for the first time, so that at a given point in the narration they were in the state corresponding to a later point in the movie. In other words a stored memory of the sequence of events was being used to anticipate what comes next, in the angular gyrus, the posterior medial cortex and the medial frontal cortex. This matches the use of recalled episodes in IM-LEPP2 as conditioning information for the prediction modules, and in particular the non-conscious route in which a retrieved sequence influences the next prediction without being replayed through the sensory pipelines.

*Open questions raised by the authors.* There are two comments in the discussion that are relevant to the design of the episode level model. The first is that a strictly event structured model with static patterns cannot be a complete description of brain activity, since subjects are accumulating information during each event, and the authors suggest that models of the dynamics inside an event would be a natural extension. The second is that information appears to be passed from the lower to the higher levels of the hierarchy primarily at the event boundaries, as in multiscale recurrent neural network models. Since the hippocampus is connected to both the angular gyrus and the posterior medial cortex, which operate at slightly different timescales, they also raise the possibility that event memories are stored at multiple temporal resolutions. This is a possibility and not an established result, but it is the arrangement that we have chosen for the episodic memory in IM-LEPP2, with a separate store and keys for each level of the hierarchy.

Taken together the results provide support for several of the design choices made in this paper, namely the segmentation of experience into nested episodes, the amodal nature of the high level representation, the storage of an episode in memory at its end, the reinstatement of the stored sequence during recall, and the use of stored sequences to anticipate the future. It should be kept in mind that the results are based on fMRI, whose temporal resolution is on the order of seconds, that the stimuli were narratives, and that the experiments cannot tell us anything about the form in which the memories are stored, or how the keys used to retrieve them are computed, which are the questions that we address in the next sections.

## Prediction Using Energy Minimization

Consider a predictive processing pipeline, for example the one shown in figure 4. Given an input $zz_m$ into the prediction module, the 'correct' output is given by $zz_{m+1}$ since it has been vetted using sensory data from the predictive coding pipeline. We can think of the sequence ${zz_{m}$ as evolving according to some probability distribution
$p(zz_{m+1}\vert zz_m)$, and the objective of the prediction module is find an approximation $p_W(zz_{m+1}\vert zz_m)$ for this distribution, such that output $xx_{m+1}$ of the 
prediction module is close to $zz_{m+1}$. 
One way to look at this problem is by noting that $zz_m$ and $zz_{m+1}$ are both grounded by information from the sensory organs, and evolve according to some unknown probabilistic distribution $p(x|zz_m)$ and the objective of the estimation problem is to estimating a distribution $p_W(x|zz_m)$ that approximates $p(x|zz_m)$, and then sample from it to generate $xx_{m+1}$.

We will pursue an energy based approach to solving this problem under the assumption that $p_W$ follows the Boltzmann distribution given by

$$ p_W(zz_{m+1}|zz_m) = {e^{-E_W(zz_{m+1};zz_m)}\over Z_W(zz_m)} $$

where $E_W$ is called the energy function with parameters $W$, and this is called an Energy Based Model or EBM. Within deep learning, these models were investigated by Hinton and his group who proposed the Boltzmann Machine as a solution to this problem (see [Energy Based Models Part 2](https://subirvarma.github.io/GeneralCognitics/2025/11/24/statmech2.html) for a description).
Hinton's original algorithm for training Boltzmann Machines was based on the concept of maximizing the likelihood function for the training data (or equivalently minimizing the KL divergence between the training data distribution and the model provided distribution). 


This solution was based on Gibbs sampling and led to excessive convergence times.

The resolution to this problem required some fundamental advances in theory, and interestingly enough the core idea that finally solved it is related to the idea of simulated annealing that was described in Part 1. It was recognized that the problem had to do with the inefficient sampling of multi-modal distributions, and the solution involved mixing noise to the system state in order to make the distribution closer to unimodal. More important was the idea of introducing this noise at various levels of intensity and then gradually reducing it from high to low values during the sampling process. It was shown that this indeed solved the multi-modality problem and led to model outputs that are currently the state of the art in image generation. These models generally go by the name of diffusion models and can be considered to be the modern versions of the Boltzmann Machines with upgraded energy functions and training algorithms.


We will adopt the energy based approach to solving this problem that result in in Energy Based Models or EBMs.
Recall that if $E_W$ is the energy function for the prediction module, then its Boltzmann distribution can be written as

$$  p_W(X|Y) = {e^{-E_W(X;Y)}\over{Z_W(Y)}} $$

where $X$ and $Y$ are vectors $X=(x^1,...,x^K), Y = (y^1,...,y^L)$ and $Z_W(Y) = \int e^{-E_W(X;Y)} dX$ is the partition function, and in general getting an estimate for it is a challenging problem.
This problem was first tackled by Hinton and his collaborators in the 1990s with the invention of the Boltzmann Machine. 



Inspired by spin glass models from condensed matter physics, this system explicitly modeled the energy $E_W$ by defining node to node interaction strengths that were learnt in the training process. The Boltzmann Machine got around the problem of estimating $Z_W$ by sampling from $p_W$, which can be done without knowing $Z_W$. Unfortunately the resulting training algorithm, called the contrastive-divergence algorithm, was not able to scale up to large network sizes.
Modern EBMs solve this problem by borrowing an idea that was used in the simulated annealing algorithm, i.e., introducing noise into the system and then gradually reducing it as the sampling progresses. These are known as diffusion models and they are behind the progress seen in realistic image generation systems in recent years.

It was also discovered recently that there is a way to sample from EBMs based on estimating the gradient of the energy function ${\partial E_W\over{\partial x_i}}$, also called the score function. This allows us to generate samples from the probability distribution $p_W(x|y)$ without knowing what its energy function $E_W$ is. 
This fundamental idea was discovered by several people around the turn of the millennium, and underlies a generative EBM model called Noise Conditioned Score Networks or NCSN.
In order to fully exploit these ideas, we also need to generalize beyond the quadratic energy functions used in Boltzmann machines.
ANNs are well suited for this task, since they provide us with a way to to model arbitrarily complex functions. Thus the energy function $E_W(x|y)$ is now a neural network and the
parameters $W$ of the ANN play the role of interaction strengths in the original Boltzmann machine.
Using this idea it becomes possible to replace the quadratic energy function in the Boltzmann machine, with an ANN which can potentially have hundreds of thousands of parameters and this results in an enormous increase in the modeling power of the resulting EBM. This also enables modern EBMs to piggyback on the advances in ANNs in recent years with powerful models such as convolutional neural networks (CNNs) and transformers used to model $E_W$.

In order to design EBMs there are two problems that have to be solved:

- How to sample from these models since the Gibbs sampling used in Boltzmann machines only applies for quadratic energy functions.
- How to train these models, since Hinton's algorithm for training the Boltzmann machines cannot be used anymore.

Boltzmann Machines featured relatively simple energy functions

$$  E_W = -\sum_i\sum_{j\lt i} w_{ij} \sigma_i\sigma_j - \sum_i b_i \sigma_i $$

where $\sigma_i$ is the spin at node $i$, which can take values ${+1,-1}$, $w_{ij}$ is the symmetric strength of the interaction between nodes $i$ and $j$ and $b_i$ the threshold for activating node $i$. The spins in these networks are probabilistically updated using Gibbs sampling

$$ p(\sigma_k = 1\vert \sigma_1,..,\sigma_{k-1},\sigma_{k+1},...,\sigma_N) = p_k = {1\over{1 + e^{-\beta h_k}}} $$

where $h_k = \sum w_{ki}\sigma_i + b_k$. 
Repeated sampling results in the network state gradually moving to an equilibrium configuration which corresponds to a local minima for the energy function.
Gibbs sampling only works if we are able to compute this conditional probability, if the energy function is modeled by an ANN then clearly this procedure no longer holds. 

Fortunately there is a way to sample from an EBM without knowing the inter-connection strengths between its nodes, and this is given by a stochastic sampling procedure called Langevin dynamics.
The discrete time version of Langevin dynamics is given by the iteration

$$ X_{n+1} = X_n -\eta \nabla_x \log p_W(X|Y) +\sqrt{2\eta}\epsilon_n,\ \ n = 0,1,2,...  $$

where $X_n = (x^1_n,...,x^N_n)$ is the state vector and $\nabla = ({\partial\over{\partial x^1_n}},...,{\partial\over{\partial x^N_n}})$ is the differential operator. 
$X_0$ is usually initialized from the Gaussian distribution, $\eta>0$ is the step size and the noise vector $\epsilon_n$ is distributed according to the Gaussian $N(0,I)$. It can be shown that in equilibrium, the distribution of $X_n$ converges to $p_W(X|Y)$  exponentially fast as $n\rightarrow\infty$ (see [Roberts and Tweedie](https://projecteuclid.org/journals/bernoulli/volume-2/issue-4/Exponential-convergence-of-Langevin-distributions-and-their-discrete-approximations/bj/1178291835.full) for a proof). Since in EBMs we want the distribution $p_W(X|Y)$ to converge to the Boltzmann distribution, substituting $p_W(X|Y) = {e^{-E_W(X|Y)}\over Z_W(Y)}$ results in

$$ X_{n+1} = X_n -\eta \nabla_x E_W(X;Y) +\sqrt{2\eta}\epsilon_n,\ \ n = 0,1,2,...  $$

Note that by taking the derivative $\nabla_x p_W(X|Y)$, the dependence on $Z_W$ goes away in the Langevin equation.
The first two terms on the RHS of this equation are just the Newton method for finding the vector $X$ at which the function $E_W(X)$ is minimized (or equivalently the probability $p_W(X)$ is maximized), while the third term adds some noise to the process. Hence the overall effect is that of moving the system state to regions of lower energy (and higher probability), while the noise term enables the iteration to occassionally jump out of local minima so that there is a greater probability that the iteration ends near a deeper minima. This equation is also sometimes referred to as the Langevin diffusion, especially for its continuous time version.

The beauty of the Langevin diffusion is that it enables us to generate samples from the distribution $p_W(X|Y)$ without having to explicitly compute the partition function $Z_W(Y)$ or even the energy function $E_W(X;Y)$, all that we need are estimates of the score function $\nabla_x E_W(X|Y)$. This frees us from the necessity of relating the energy function back to the inter-node interactions and enables sampling from arbitrarily complex energy functions. Note that unlike the Gibbs equation the Langevin equation can also be used for the case when the state $X_n$ is a collection of real numbers.
Although not very well known yet, the Langevin diffusion is probably the most important equation in the modern theory of generative models.

### How to Train the EBM: The Maximum Likelihood (MLE) Algorithm

As before let $p(X|Y)$ and $p_W(X|Y)$ be the probability distributions for the training examples and the model respectively. Since it is an EBM, we can write $p_W(X)$ as

$$ p_W(X|Y) = {e^{-E_W(X;Y)}\over Z_W(Y)}$$

Assuming we are given $M$ training samples $(X_1,Y_1)...,(X_M,Y_M)$, 
in order to learn this model using MLE, we have to maximize the log-likelihood function given by

$$ L(W) = {1\over M}\sum_{i=1}^M \log p_W(X_i|Y_i) = E_{p(X|Y)}[\log p_W(X|Y)]  $$

This can be written as

$$ L(W) =  -{1\over M}\sum_{i=1}^M E_W(X_i|Y_i) - \log Z_W(Y) $$

The maximization can be done by using the gradient ascent algorithm, 
$w_i \leftarrow w_i + {\partial L(W)\over{\partial w_i}}, i =1,...,P$, which can be written in vector form as

$$ W\leftarrow W + \nabla_W L(W) $$

but in order to do this we need to estimate $\nabla_W L(W)$ which can be done using the following steps.

Differentiation of $\log\ p_W(X|Y)$ leads to

$$ \nabla_W\log\ p_W(X|Y) = -\nabla_W E_W(X;Y) - \nabla_W \log Z_W(Y) $$

The first gradient term $-\nabla_W E_W(X;Y)$ can be evaluated by using an automatic differentiator. 
It can be shown that (see [Song and Kingma](https://arxiv.org/abs/2101.03288) for a derivation)

$$ \nabla_W \log Z_W(Y) = E_{p_W(X|Y)}[-\nabla_W E_W(X;Y)] $$ 

so that

$$ \nabla_W\log p_W(X|Y) = -\nabla_W E_W(X;Y) + E_{p_W(X|Y)}[\nabla_W E_W(X;Y)]  $$

It follows that

$$ \nabla_W L(W) = E_{p(X|Y)}[\nabla\log p_W(X|Y)]   = -E_{p(X|Y)}[\nabla_W E_W(X);Y] +  E_{p_W(X|Y)}[\nabla_W E_W(X;Y)] $$

The first term in the derivative is evaluated by using samples from the training dataset which are distributed according to $p(X|Y)$, while the second term is evaluated by using samples 
generated by the model, which are distributed according to $p_W(X|Y)$.
The first term decreases the energy for data points that belong to the training set, while the second term increases the energy for data samples that are generated from the model. 
For the case when $E_W(X;Y)$ is a expressed by an ANN such a transformer or a CNN, this derivative can be computed using automatic differentiators.

The MLE based technique hinges on getting samples from the model which are distributed according to $p_W(X|Y)$ and since we can no longer use Gibbs sampling, we resort to using Langevin sampling instead

$$ X_{n+1} = X_n - \eta\nabla_X E_W(X_n;Y) +\sqrt{2\eta}\epsilon _n $$

where $\epsilon_n$ is drawn from a normal distribution $N(0,I)$. The gradient $\nabla_X E_W(X;Y)$ can be computed using automatic differentiators.

This algorithm suffers from the same issues that plagued the Boltzmann machine and led to long sampling times thus limiting its scalability to few hundred nodes at most.
[Gap, Song et.al.](https://arxiv.org/abs/2012.08125) proposed a way to get around this problem, and this is covered in the next section.

For the special case of the Boltzmann machine the gradient for the loss function is given by the Hebbian learning rule

$$ {\partial L(W)\over{\partial w_{ij}}}  = \beta (<\sigma_i\sigma_j>_{data} - <\sigma_i\sigma_j>_{model}) $$

This is a special case for the more general equation above, and can be recovered by noting that the energy function for the Boltzmann machine is given by

$$  E = -\sum_{i}\sum_{j\lt i}w_{ij}\sigma_i\sigma_j - \sum_{i}\sigma_{i} b_i $$

**The Diffusion Recovery Likelihood (DRL) Algorithm**

The DRL algorithm is inspired by the simulated annealing technique and is based on the idea of injecting noise at various levels of intensity during the sampling process. 
Before we describe this, lets look at MLE for the case when the data samples $X$ are perturbed by Gaussian noise so that

$$  X' = X + \sigma\epsilon $$

where as before $\epsilon$ is distributed according to $N(0,I)$. We will try recover the data samples $X$ from the noise samples $X'$ by using an EBM model with parameters $W$.
If as before, $p_W(X|Y)$ is distributed according to

$$ p_W(X|Y) = {e^{-E_W(X;Y)}\over Z_W(Y)}$$

then using Bayes rule it can be shown that the conditional probability $p_W(X\vert X',Y)$ is distributed according to

$$ p_W(X\vert X',Y) = {1\over Z'_W(Y)} e^{-E_W(X;Y) - {1\over{2\sigma^2}}\vert\vert X'-X\vert\vert^2} $$

where $Z_W(Y) = \int e^{-E_W(X;Y) - {1\over{2\sigma^2}}\vert\vert X'-X\vert\vert^2} dX$ is the partition function for the conditional EBM. The extra quadratic term causes the resulting energy landscape to be localized around $X'$, thus making it less multi-modal and easier to sample from. When $\sigma$ is small, the conditional distribution is approximately single mode Gaussian.

We can define a maximum likelihood function $J(W)$ for the conditional distribution, given by

$$ J(W) = {1\over M}\sum_{i=1}^M \log p_W(X_i\vert X'_i,Y) $$

and the objective is to recover the clean sample $X_i$ from the noisy sample $X'_i$ by maximizing this likelihood. It can be shown that the corresponding Langevin sampling is given by

$$ X_{n+1} = X_n - {\eta}[[\nabla_X E_W(X_n;Y) - {1\over{\sigma^2}}(X'_n-X_n)] +\sqrt{2\eta}\epsilon _n $$

When this iteration converges the resulting $X$ value will be distributed according to $p_W(X\vert X',Y)$. 

The model is then updated according to $W\leftarrow W + \nabla_W L(W)$, where the gradient is given by

$$ \nabla_W L(W) = -E_{p(X\vert X',Y)}[\nabla_W E_W(X;Y)] +  E_{p_W(X\vert X',Y)}[\nabla_W E_W(X;Y)] $$

Note that the term ${1\over{\sigma^2}}(X'_n-X_n)$ does not appear in this equation since its derivative with respect to $W$ is zero.
It can be shown that given enough data, maximizing $J(W)$ leads to unbiased estimates of the parameters $W$ (see Appendix A2 in [Gao, Song et.al.  ](https://arxiv.org/abs/2012.08125) for a proof).

Since the recovery likelihood method described to recover $X$ from $X'$ works well only well the noise level $\sigma$ is small, we can learn a sequence of recovery likelihoods, each of which has a small noise level. In order to do this, a data sample $X(0)$ is perturbed in a sequence of steps to create noisy samples $X(1),...,X(T)$ given by

$$ X(t+1) = \sqrt{1-\sigma^2(t+1)} X(t) + \sigma(t+1)\epsilon_{t+1},\ \ t=0,1,...,T-1 $$

Defining $A(t) = \sqrt{1-\sigma^2(t+1)} X(t)$, we get a sequence of conditional EBMs

$$ p(A(t)\vert X(t+1),Y) = {1\over{Z'_W(X(t+1),Y,t)}} e^{-E_W(A(t),Y,t) -{1\over{2\sigma^2(t)}} \vert\vert X(t+1)-A(t)\vert\vert^2}\ \ \ \ t=0,1,...T-1 $$

where $E_W(A(t),t)$ is defined by an ANN with parameters $W$ which is conditioned on $t$. 
The corresponding Langevin sampling of the conditional distribution is given by

$$ A_{n+1}(t) = A_n(t) - \eta[\nabla_A E_W(A_n(t),Y,t) -  {1\over{\sigma^2(t)}} (X(t+1)-A_n(t))] +\sqrt{2\eta}\epsilon _n,\ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ (17) $$

Once we have a sample from the conditional distribution $p_W(Y\vert X(t+1),Y)$, it is plugged into the expression for the gradient of the log likelihhod loss function

$$ \nabla_W L(W,t) = -E_{p(Y\vert X(t+1),Y)}[\nabla_W E_W(A,Y,t)] +  E_{p_W(A\vert X(t+1),Y)}[\nabla_W E_W(A,Y,t)] $$

which then gets plugged into $W\leftarrow W + \eta \nabla_W L(W,t)$  to estimate the model weights.
Given $X(t+1)$, the $A$ sample is drawn from the training data for the first expectation, while it is drawn from the conditional distribution $p_W(A\vert X(t+1),Y)$ defined by the model with parameters $W$ using the Langevin sampling equation given above, for the second expectation. 

The complete training and inference algorithms are given below. Note that during inference we start with a pure noise image $X(T)$, and the gradually denoise it by successively sampling from the conditional probability $p_W(X(t)\vert X(t+1),Y)$ until we get to $X(0)$.
The output $X(t)$ of step $t$ is then fed into the fed into the next step to estimate $X(t-1)$.

![](https://subirvarma.github.io/GeneralCognitics/images/stat230.png) 

Figure 8: Diffusion Based Prediction Pipeline

The above figure shows the inference process in the DRL diffusion algorithm. As a result of the training we learn  L energy functions $E_W(x;zz_n,zzz_m,t), t=1,...,L)$ with  decreasing levels of Gaussian noise from variances $\sigma_L$ to $\sigma_1$. When generating a new prediction $xx_n$, the system executes each of these stages in series, and at each stage, the Langevin equation (see figure below) is run K times. The number of iterations per stage can be adjusted depending upon the difficulty of reaching the minimum, which can be evaluated based on the $E_W$ value.

![](https://subirvarma.github.io/GeneralCognitics/images/stat229.png) 

Figure 8: Illustrating a single iteration of Langevin sampling




-------------------------------------------



All these advances in EBM models are impressive, but is there any fundamental benefit to using them over non-EBM models since it seems that both types of models are equally good at various tasks? The current generation of non-EBM models are based on the backprop algorithm for training, and this can be considerably accelerated with the help of GPUs. However this comes with the problem of sky-rocketing energy consumption for large model sizes. If EBM models can be engineered for lower energy consumption then this would constitute a major benefit.  If the sampling operation is implemented using analog components and can take advantage of the
the physical properties of the hardware substrate on which these systems are built then it can potentially lead to huge savings in energy consumption.

### An Alternative Approach to Building EBMs

The IM-LEPP2 system models the process of prediction by using an energy function $E_W$. In this section we explore the inner structure of this function  and how it can be learnt.
At a high level, the problem boils down to the following: Given a sequence of $K$ input-output vector pairs $(zz_n, zz_{n+1}),(zz_{n+1}, zz_{n+2})....,(zz_{n+K}, zz_{n+K+1})$, find some function $f_W$ such that $zz_{m+1} = f_W(zz_m)$, where the test vector $zz_m$ falls outside the training data set. 

This problem falls squarely within the purview of Deep Learning models, and one can model $f_W$ using a feed forward network or a convolutional neural network for example.
However the model can be made more powerful by formulating it as an iterative computation, as follows: Consider the repeated application of the operator $f_W(x;zz_m)$ so that the 
partial solution $x^t$ is given by

$$  x^t = f_W(x^{t-1};zz_m) $$

where the final prediction $x^T = xx_{m+1}$ after $T$ successive application of $f_W$. The iteration ensures that if the test example is more complex than the training examples, the the system can still get to the answer by carrying out more steps of the iteration. In order to implement this iteration, we need to specify a termination condition, which is a non-trivial problem.
Energy based models $E_W$ constitute a class of systems that have a natural termination criteria, and work through the minimization

$$ x = \arg\min E_W(x;zz_m) $$

so that an individual step is given by

$$ x^t = x^{t-1} - \lambda\nabla_x E_W(x^{t-1};zz_n) $$

where $\lambda$ is the step size of the gradient descent step. This computation is repeated until $x^t$ is at a minima of the energy landscape, so that $E_W(x^t;zz_n) = E_W(x^{t-1};zz_n)$. Hence finding the local minimum of the energy landscape provides a natural mechanism to halt the computation. Note that this iteration can be improved by introducing randomness into it, so that it doesn't get stuck in non-optimal minima (we will have more to say on this shortly).

**Estimating Model Parameters**

Given $xx^N_{m+1}$ which is the result of the gradient descent after $N$ steps, and and the corresponding ground truth value $zz_{m+1}$, 
the parameters $W$ of the energy landscape can be learnt by solving the minimization problem (The parameter $N$ is kept fixed during training, while during inference it varies depending on the difficulty of the prediction).

$$  L_{MSE}(W) = ||xx^N_{m+1} - zz_{m+1}||^2 $$

Strictly speaking this requires a differentiation through the underlying optimization procedure (see [Finn et.al.](https://arxiv.org/abs/1703.03400)), which involves the computation of second order gradients across optimization steps. However it has been found (see [Du et.al.](https://arxiv.org/abs/2206.15448)) truncating the back-propagation to the last optimization step maintains good performance at faster training speed.

An alternative probabilistic algorithm for doing EBMs is by using several stages of noise annealing, with Langevin diffusion steps at each stage. This algorithm requires us to use a preset number of annealing stages, since the noise series has to follow a pre-defined schedule. This works well for image prediction systems, however in the case of language and reasoning models, the number of stages is a function of the level of difficulty of the problem being solved and hence cannot be set in advance. Working directly with the energy function avoids this problem since we can vary the number of stages as a function of a stopping rule. The direct energy based approach has the following additional benefits:

![](https://subirvarma.github.io/GeneralCognitics/images/stat210.png) 

Figure 5: A Model for the Energy Function

Figure 5 shows a model for computing the energy function $E(x;zz_m;{zzz_m})$. Following the encoder Transformer architecture, it consists of two stages: The first stage uses cross attention between the current state $x$ and the retrieved information, either from working memory or episodic memory (One can also have a design in which the two are concatenated together, for now we will assume that one or the other is chosen under the direction of the Executive Controller). The cross attention operation retrieves the parts of the memory that are most relevant to the state of the pipeline. It is followed by a feed forward network or FFN. I have chosen to feed $zz_m$ directly into the FFN rather than through the cross attention, with the reasoning being that cross attention is a mechanism for choosing the relevant part of a sequence while $zz_m$ is current state of the pipeline and serves as a type of short term memory.

Note 1: In the Transformer architecture the FFN follows a three layer design and plays the role of a key-value parametric memory and has a particular design with non-linearity in the middle layer, but not in the other two layers. 
It is not clear whether we should follow the same design. For example the energy function in  [Du et.al.](https://arxiv.org/abs/2206.15448) (see Table 01) uses the ReLu activation all layers. Strictly speaking the FFN is not acting as a key-value memory in IM-LEPP2, since the parametric memory is captured in the minima of the energy landscape $E_W$.

Note 2: We can presumably add a positional encoder to the recalled memory sequences. Do you have any opinion for the best way to do this? Please see [Fountas et.al](https://arxiv.org/abs/2407.09450) for a Transformer architecture which has modified to use episodic memory. They use a fixed positional embedding as in [Raffel et.al](https://arxiv.org/abs/1910.10683). In general I am wondering whether the design can learn anything from design of scaffoldings in the hippocampus (as in the TEM machine).
If you take a look at [Zacks et al](https://pmc.ncbi.nlm.nih.gov/articles/PMC2852534/) they talk about event models that provide a stable representation of the current event to guide perceptual processing and event schemata that contain previously learned information about sequential structure of activity. I am assuming these have o do with how information is organized in the hippocampus, with positional embeddings being one way to do this. I haven't read the TEM paper in detail, but does it show a way in which these structures can be learnt from data? If so how can we incorporate the ideas from there into IM-LEPP2?


**Is Prediction Using Energy Minimization Biologically Plausible?**

About a hundred years ago, physicists proposed the Ising model as an explanation for the phenomenon of magnetism (see [paper 1](https://subirvarma.github.io/GeneralCognitics/2025/11/24/statmech1.html) for discussion of this model). It was modeled by using a system of nodes interacting with each other, such that if the neighbors of any one node were in a particular state (which in the Ising model could be +1 or -1), then that node also had a higher probability of being in that state. This model led to an elegant explanation for the existence of two phases in magnets, and it was later extended to the so-called spin glass systems which featured more complex interactions between nodes. It was subsequently shown that spin-glasses exhibit many more phases in equilibrium, and this property was exploited in the Boltzmann Machine proposed by Hinton and Sejnowski. They showed that the equilibrium state of the Boltzmann Machine could be trained to follow a certain distribution which could be chosen to be the distribution of states from a training dataset. 
The Boltzmann Machine was restricted to systems with binary nodal states and its design required that the interaction strength between each pair of nodes be specified. However it could be be considered to be an initial model for the prediction module in the brain, and in recent years it has been extended to a class of models called diffusion models that work at a higher level of abstraction, by directly modeling the energy function $E_W(x_1,...,x_N)$


Consider a system consisting of a set of nodes, each of which can be in state $$ or $-1$. 
This model proposed that the nodes interact with each other and this probabilistically influences that state that a node finds itself in. In particular, the probability that a node is in state $1$ is given by

$$ p(\sigma_k = 1) = p_k = {1\over{1 + \exp(-\beta h_k)}} $$

where $\beta={1\over T}$ is the inverse of the temperature, and

$$ h_k = J\sum_i \sigma_i $$

where the summation is taken over all the nodes $i$ that are interacting with node $k$. If the system is allowed to evolve, it settles into an equilibrium in which the probability $p(\sigma_1,...,\sigma_n)$ of being in state $(\sigma_1,...,\sigma_n)$ is given by the Boltzmann distribution

$$  p(\sigma_1,...,\sigma_n) = {e^{-\beta E_i}\over{Z}} $$

where $E_i = -J\sum_{i=1}^N\sum_{j=1}^{nn(i)}\sigma_i\sigma_j $$

It was shown that the Ising model in two dimensions exhibits phase transitions below some critical temperature $T_c$, so that in equilibrium there is a net positive magnetization $+m$ or a net negative $-m$. The process of getting to equilibrium can be understood as due to minimization of a free energy function for the system, as first pointed out by Lev Landau. 

$$ h_k = \sum_i w_{ki}\sigma_i + b_k $$

The prediction module in IM-LEPP2 plays a critical role in predicting the next state for the various pipelines in the model. In this section we discuss two issues:

 - A biologically plausible mechanism by which this module is implemented in the brain.
 - Techniques for simulating the prediction module by means of an artificial neural network.






![](https://subirvarma.github.io/GeneralCognitics/images/stat228.png) 

Figure 4: Energy minimization steps in the prediction module

We will adopt the methodology of directly minimizing the energy function $E_W(x;zz_m,{zzz_m})$ through multiple gradient descent steps, which results in an iterative computation with a natural termination criteria. The output of this algorithm $xx_{m+1}$ is obtained by solving the optimization problem

$$ xx_{m+1} = arg\ min_{x}\ E_W(x; zz_m,{zzz_m}) $$

using a variable number of individual gradient descent steps

$$  x^t = x^{t-1} - \lambda\nabla_x E_W(x; zz_m,{zzz_m})  $$

where $\lambda$ is the step size. This iterative computation is repeated until $x^t$ is at a local minima of the energy landscape. Thus finding a local minima provides a natural mechanism to halt the iterative computation. 



## Transformer Models

In the last few years there have been several proposals that have been made to improve upon Transformer models. These proposals can be broadly classified into the following categories:

- Loop Transformers and Universal Transformers: The basic idea in these models is to repeat a single Transformer block multiple times (with shared parameters), and has been shown to have similar performance to a full Transformer, while saving on parametric memory. This aspect is directly incorporated in IM-LEPP2, since if we regard each step of $E_W$ minimization as being roughly equivalent to a Transformer block, then multiple invocations of the gradient descent during the process of energy minimization are equivalent to the multiple invocations of the Loop Transformer block.

- Techniques to propagate the latent state: The amount of thinking that a Transformer can do is tied to the number of blocks it has in each column, which is a fixed number. In some sense the thinking process has to re-start in a new prediction column, and the information in the latent state from the previous column is lost. There have been some recent proposals to correct this by propagating the final latent state from between successive columns, most notably in the Full Bandwidth Transformer. This is done natively in the IM-LEPP design, since the system latent state is propagated between successive prediction stages.
- Techniques to break up a long context into chunks, and then choose a subset of these chunks during the prediction process (as in [Raffel et.al](https://arxiv.org/abs/1910.10683)): IM-LEPP2 incorporates this design choosing appropriate chunks from its episodic memory store during the prediction process.

Note: There remains one different between the two: Transformers do multiple independent 'episodic' memory accesses during the course of a single prediction, while IM-LEPP2 uses the same recalled episode. How important is it to do multiple memory accesses? I have been reluctant to add this to the design, since every memory access changes the context, and thus the energy landscape, which might mess up the energy minimization process (this goes back to a discussion we had). On the other hand emitting intermediate tokens is probably fine and forms part of the CoT process.

In summary, recent Transformer models have begun to incorporate features that make them closer to the IM-LEPP2 design. Since IM-LEPP2 itself was inspired by experimental evidence collected over the years from neuroscience about how the brain operates, this convergence brings the latest Transformer design improvements closer to the biological brain.
There was a nice survey of the correspondences between the Transformer and brains that was published recently (see [Summerfield et.al.](https://www.cell.com/neuron/fulltext/S0896-6273(26)00643-4).
I am curious to get your reading on this paper and how its lessons apply to IM-LEPP2.

There is another class of models that have been proposed recently called reasoning models.
In Transformers reasoning requires multiple invocations of the prediction block within a column, and if the number of blocks is fixed, then it leads limitations in the reasoning process. Some information is propagated to the next column using the predicted token, but most of the information in the final latent state is lost. The IM-LEPP2 model facilitates reasoning through two mechanisms: 
(1) Through the multistep gradient descent based minimzation of the energy function, in which the number of steps is variable, hence can change depending upon the difficulty of the reasoning problem, 
(2) Since the final latent state is sent to the next prediction module, this avoids the problem that Transformers have of loosing the latent state information. Furthermore the new prediction module utilizes fresh conditioning vectors, which prevent the recurrent state from decaying over time.

