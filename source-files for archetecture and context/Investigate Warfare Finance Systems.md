# Pattern A: Reverse-engineering the intermediary system

Let's approach this as a network-forensics investigation, not just a graph-analysis exercise.

Our central question is:

Does the network use intermediary organizations to connect funding sources, contracting entities and delivery channels in ways that make the overall system harder to understand from any single relationship?

That is a testable hypothesis—not a conclusion that wrongdoing occurred.

We need to distinguish three different things:

1. The website's technical framework — how `whofundedgenocide.com` stores, connects and visualizes the data.
2. The real-world organizational framework — how clients, agencies, intermediaries, subcontractors and media outlets are connected.
3. The financial and operational workflow — how money, contracts, services and deliverables move through those relationships.

The network data can help us reconstruct the second and third. The website's source code and public technical evidence may help identify the first. We should not assume that the system used by the website is the same system used by the organizations represented in it.

## 1. The framework I found

The site's published data confirms that its map is designed as an evidence-linked, directed, multilayer network. It publishes entity and relationship tables, source records, checksums, and exports compatible with Gephi and Cytoscape. The site's documentation distinguishes actual reported payments from orders, spending ceilings and relationships where entities are merely named together.

an interactive map of the money

### The data architecture

Original records

FARA filings · procurement records · other public documents

Entity and relationship tables

IDs · source/target · relationship type · amount · period · source ID

Network analysis

Gephi / Cytoscape-compatible exports

Interactive website

Search, select entities, inspect evidence

One important limitation: Gephi and Cytoscape are explicitly supported export formats, not confirmed as the software used to render the live website. I haven't established the website's exact JavaScript visualization library or backend framework from the accessible evidence.

For our own reverse engineering, Python with pandas and NetworkX is sufficient to reproduce and challenge the site's graph calculations. We can use a directed graph with typed edges rather than treating every line as equivalent.

## 2. Pattern A: What role does the intermediary play?

I re-ran the analysis on the `chain` board in your uploaded CSVs. The graph contains 134 entities and 145 unique undirected connections. The board is a curated collection of relationships, not a complete representation of all activity.

## The observed structure

State of Israel / Lapam

Named as connected to the engagement; these particular edges do not record a payment

Client / agency relationship

## Havas Media Germany GmbH

Reported receipt by Clock Tower: $15 million

Six payments, October 2025–March 2026

Reported incoming funds

## Clock Tower X LLC

Central contractor and campaign delivery hub

8 payment recipients

## $13.062M

Reported disbursements

13 listed channels

Websites and video-channel relationships

Source: the uploaded `chain` board and its linked filing evidence. Channel relationships indicate publication or targeting records, not necessarily payment to each channel.

an interactive map of the money

+1

### What makes this an intermediary pattern?

Clock Tower X connects two types of downstream activity in the same graph:

- Financial distribution: the filing reports payments to eight recipients for direct engagement, media placement, advertising, content creation, consulting, content optimization, sentiment analytics and polling.
- Content distribution: the graph links Clock Tower X to websites and video channels, with further links from some channels to platforms such as YouTube and Rumble.

That is a meaningful structural observation: one contractor is associated with both a payment-distribution layer and a content-delivery layer. The original FARA material describes the engagement as strategic communications and media work, which is consistent with that broad structure.

Who Funded Genocide

+1

It does not automatically establish that the intermediary was intended to conceal funding, that all recipients acted in coordination, or that the content was deceptive.

## 3. The first quantitative test

I measured how much the graph depends on individual nodes.

| Measurement | Result | Interpretation |
|---|---|---|
| Clock Tower X degree | 23 | Many direct connections in the undirected graph |
| Clock Tower X betweenness | 0.295 | Several shortest paths pass through it |
| Havas Media Germany degree | 8 | Fewer direct connections in this graph |
| Havas Media Germany betweenness | 0.440 | More central on shortest paths in this graph |
| Entities reachable downstream from Clock Tower X | 24 | Directed paths reach payment recipients, channels and related nodes |
| Entities reachable downstream from Havas | 53 | Includes Clock Tower's branch and separate Havas-related branches |

Reachability and centrality are calculated from the supplied board. They depend on the selected edges and their directions; they are not measures of culpability or intent.

The surprising result is that Havas has higher betweenness than Clock Tower X, despite having fewer direct connections. That is consistent with Havas serving as a connector between multiple branches in this particular graph.

However, we need to be careful with direction. The edge from the State of Israel to Havas is a relationship described in the records, not a documented direct cash transfer. The $15 million receipt is specifically recorded from Havas to Clock Tower X. We should not turn those two different edges into a claim that the State of Israel directly transferred $15 million to Clock Tower X.

## 4. The counterfactual test: what happens if we remove the intermediary?

This is the most useful next test for Pattern A.

In the undirected version of the supplied graph, removing Clock Tower X breaks the network into more separate components. That indicates that Clock Tower X functions as a bridge between several groups of nodes.

But this is partly expected from the graph's construction: many payment and publishing edges were recorded directly against Clock Tower X. A star-shaped set of relationships will make the hub look important by definition.

To test whether its intermediary role is genuinely unusual, we need to compare it against alternative explanations:

1. Hub effect: Does any contractor with 8 payment recipients and 13 content relationships have similar centrality?
2. Record-keeping effect: Does Clock Tower appear unusually central simply because its filings list many recipients and channels in greater detail than other contractors' filings?
3. Functional intermediary effect: Does Clock Tower connect otherwise disconnected funding and delivery groups that would not be connected without it?
4. Financial intermediary effect: Do funds pass through Clock Tower to multiple downstream firms, and can each of those transfers be traced to a documented service or deliverable?

The current graph supports the third question as a structural lead, and the fourth as an auditable financial question. It does not yet answer either one completely.

## 5. What I would investigate next

The strongest next move is to create an evidence-weighted, directed graph in which we keep these edge classes separate:

- Confirmed receipts and disbursements
- Contracts and orders not yet shown to be paid
- Named client or principal relationships
- Publishing, targeting and platform relationships
- Ownership or control links, but only where independently documented

Then we can compute centrality on three separate layers: financial flows, contractual relationships and content distribution. If Clock Tower remains unusually central across all three layers, and matched contractors do not show the same pattern, the intermediary hypothesis becomes stronger.

The best test is not whether the network looks complicated. It is whether a specific intermediary is demonstrably necessary to connect otherwise separate parts of the documented system, after accounting for the amount of detail available in each source.

That is the next step I recommend for Pattern A.
