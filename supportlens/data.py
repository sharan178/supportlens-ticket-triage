"""Generate synthetic support tickets with scenario groups for honest evaluation."""
import random
from dataclasses import dataclass

# Each route has six distinct scenarios; one scenario per route is held out.
SCENARIOS = {
    "Billing": [
        "the invoice lists a charge I do not recognize",
        "my subscription renewed twice and I need a refund",
        "the card payment was declined despite a valid balance",
        "our receipt is missing the tax details",
        "the plan upgrade cost differs from the quote",
        "we paid the statement but it still shows an outstanding balance",
    ],
    "Account Access": [
        "I cannot sign in even with the correct password",
        "the password reset email never arrives",
        "my verification code expires immediately",
        "I need to change the email linked to the account",
        "the login portal keeps redirecting me to the sign in page",
        "a colleague is locked out after multiple authentication attempts",
    ],
    "Technical": [
        "the dashboard returns an internal server error",
        "the mobile app crashes when opening the report",
        "the integration endpoint returns a timeout",
        "our export downloads a blank file",
        "the search page fails when filtering results",
        "the service responds with an unexpected API status code",
    ],
    "Product Guidance": [
        "where can I configure notification preferences",
        "how do I create a saved view for this dashboard",
        "can you explain the difference between these reports",
        "we want instructions for setting up a new integration",
        "is there a guide for exporting the activity history",
        "how can I invite another teammate to our workspace",
    ],
}
IMPACT = {
    "High": [
        "Our entire team is blocked and we cannot complete the work.",
        "This is affecting multiple users and there is no workaround.",
        "We have a deadline today and this is stopping essential work.",
        "Critical work is halted until this is fixed.",
        "The whole department is affected and operations cannot continue.",
        "All users are impacted and a business process is down.",
    ],
    "Medium": [
        "Work can continue for now using a temporary workaround.",
        "One teammate is affected and we need a resolution this week.",
        "There is a partial impact but most tasks are still available.",
        "This slows our work, though an alternative is available.",
        "The issue is recurring but not blocking every task.",
        "We can proceed manually until the issue is resolved.",
    ],
    "Low": [
        "There is no immediate impact; I am checking for future use.",
        "Whenever convenient, could you clarify this?",
        "This is a general question and there is no deadline.",
        "The current workflow is fine; I am just curious.",
        "This is a non-urgent request for additional information.",
        "No work is blocked and it can wait.",
    ],
}
INTRO = ["Hi support,", "Hello team,", "Could you help?", "We noticed that", "I have a question:", "Please check this:"]
ENDING = ["Thanks.", "Please advise.", "Any guidance would help.", "Thank you for looking.", "Can you take a look?"]
CONTEXT = ["This happened this morning.", "We tried again yesterday.", "I am using the web interface.", "This concerns our workspace.", "I can provide more details.", "The account is up to date."]

@dataclass(frozen=True)
class Ticket:
    text: str
    route: str
    priority: str
    scenario_id: str

def make_tickets(seed=42, repeats=9):
    rng = random.Random(seed)
    records = []
    for route, scenarios in SCENARIOS.items():
        for i, scenario in enumerate(scenarios):
            for priority, impacts in IMPACT.items():
                # Reserve a wholly different impact phrasing for each holdout scenario.
                allowed_impact = impacts[:-1] if i < 5 else impacts[-1:]
                for _ in range(repeats):
                    parts = [rng.choice(INTRO), scenario + ".", rng.choice(allowed_impact),
                             rng.choice(CONTEXT), rng.choice(ENDING)]
                    records.append(Ticket(" ".join(parts), route, priority, f"{route}:{i}"))
    rng.shuffle(records)
    return records

def split_tickets(records):
    train = [r for r in records if not r.scenario_id.endswith(":5")]
    test = [r for r in records if r.scenario_id.endswith(":5")]
    return train, test
