# Context Enrichment for Declarative Process Models

This repository contains the material used in the experiment to enrich declarative process mining constraints with attribute-based violation information and to generate human-readable explanations of the discovered knowledge.

## Repository Structure

### `approach/`

This folder contains the artifacts supporting the proposed enrichment approach.

#### `example_log.xes`
An example event log used in the experiment.

#### `example_output.csv` / `example_output.json`
These files contain the results of declarative process mining performed with MINERful.
MINERful repository: https://github.com/Process-in-Chains/MINERful

A sample of the discovered constraints serves as the starting point for the enrichment process. First, activating instances are manually labeled according to whether they lead to a violation or not. Next, punctual information, namely timestamps and resources associated with activations leading to violations, is added. Finally, the `attribute_extractor_violations` procedure is applied to identify attribute-range conditions associated with violation-inducing activations.


#### `LLM_example.pdf`
An example interaction with a Large Language Model (LLM) used to generate natural-language explanations of enriched declarative constraints.

The examples illustrate how explanations can be produced at different levels of context enrichment.


### `questionnaire/`

This folder contains the questionnaire used to evaluate the generated explanations.

The PDF documents provide the complete set of questions presented to participants. The `results/` subfolder contains the collected data used in the evaluation.


## Overview

This repository provides examples, experimental artifacts, and supporting materials for the proposed context-enrichment approach for declarative process models. 
