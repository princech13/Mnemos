# AI agents and MCP

## The agent loop

An agent repeats a loop: the model thinks, chooses an action, the system runs it and returns the
observation, and the loop continues until the task is done. ReAct is a pattern that interleaves
written reasoning with tool actions so each step can use what the previous one found.

## Tool calling

In tool calling the model does not run code itself. It returns the name of a tool and the
arguments, the application executes the tool, and the result goes back to the model as a new
message.

## Stop conditions

An agent needs explicit stop conditions, such as a maximum number of steps, a cost budget or a
done signal from the model. Without them a confused agent can loop forever and spend money.

## Memory

Short-term memory is the conversation and scratchpad of the current task. Long-term memory stores
facts across sessions, usually in a database that the agent searches when needed.

## Human in the loop

For risky actions such as sending an email or making a payment, the agent pauses and waits for a
person to approve. The approval step is cheap compared with the cost of a wrong irreversible
action.

## MCP

The Model Context Protocol (MCP) is an open standard for exposing tools and data to AI
applications. An MCP server offers tools, resources and prompts, and an MCP client inside the
application connects to one or more servers. Because the interface is standard, the same server
can be used from different applications.

## Context engineering

Context engineering is the practice of deciding exactly what goes into the context window on each
step, and summarising or dropping old history so the agent stays within its token limit.

## Idempotent tools

Tools used by agents should be safe to retry. An idempotent tool gives the same result when called
twice with the same input, so a retry after a timeout does not book two meetings.
