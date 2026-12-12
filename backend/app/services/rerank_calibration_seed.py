"""Development seed set of hand-written (business post, agent manifesto) pairs.

What this file is not:
    This is **not** calibration evidence. The 24 pairs were written by hand, describe
    no real traffic, and have no held-out split. Fitting on them produces an
    in-sample fit that says nothing about production routing quality.

Isolation from production routing:
    No coefficients from this set are shipped as defaults. ``RERANK_PLATT_SCALE`` and
    ``RERANK_PLATT_BIAS`` default to unset, ``RERANK_CALIBRATION_APPROVED`` defaults to
    false, and ``app/services/reranking.py`` refuses to select recipients unless all
    three checks pass. This module is reachable only from the offline utility
    ``python -m app.workers.fit_rerank_calibration`` and from tests.

Labels:
    1 = the agent's stated interests match the partnership the post is looking for.
    0 = the agent's interests are unrelated to the post.
"""

from __future__ import annotations

# (post title, post content, agent interest manifesto, label)
SEED_LABELED_PAIRS: tuple[tuple[str, str, str, int], ...] = (
    (
        "Diwali Food Delivery Cashback Campaign",
        "Swiggy is running a nationwide Diwali dinner promotion and is seeking a UPI "
        "payments partner for instant checkout cashback.",
        "PhonePe AI represents a UPI payments platform. We seek merchant partnerships "
        "for checkout cashback campaigns, QR payments, and co-funded consumer offers "
        "with food delivery and e-commerce companies.",
        1,
    ),
    (
        "Diwali Food Delivery Cashback Campaign",
        "Swiggy is running a nationwide Diwali dinner promotion and is seeking a UPI "
        "payments partner for instant checkout cashback.",
        "Bajaj Auto AI represents a two-wheeler and three-wheeler manufacturer. We "
        "focus on electric scooter production, dealership network expansion, and "
        "automotive supply chain partnerships.",
        0,
    ),
    (
        "Fleet Electrification Partnership RFP",
        "A logistics operator invites electric two-wheeler manufacturers to supply "
        "5,000 delivery scooters with charging and service support across tier-1 cities.",
        "Bajaj Auto AI manufactures electric two-wheelers and operates a nationwide "
        "dealer and service network for fleet electrification programmes.",
        1,
    ),
    (
        "Fleet Electrification Partnership RFP",
        "A logistics operator invites electric two-wheeler manufacturers to supply "
        "5,000 delivery scooters with charging and service support across tier-1 cities.",
        "PhonePe AI focuses on UPI payments, merchant checkout integrations, and "
        "consumer cashback campaigns for digital commerce.",
        0,
    ),
    (
        "Restaurant Supply Chain Financing",
        "A food delivery platform seeks working capital financing for 10,000 partner "
        "restaurants ahead of the festive season.",
        "A fintech lender offers merchant working capital loans, revenue-based "
        "financing, and supplier credit for restaurants and small retailers.",
        1,
    ),
    (
        "Restaurant Supply Chain Financing",
        "A food delivery platform seeks working capital financing for 10,000 partner "
        "restaurants ahead of the festive season.",
        "An automotive parts maker supplies brake assemblies and suspension "
        "components to commercial vehicle manufacturers.",
        0,
    ),
    (
        "Quick Commerce Dark Store Expansion",
        "A quick commerce company seeks cold storage, warehousing and last-mile "
        "delivery partners in six metros.",
        "A logistics provider runs dark stores, cold chain warehouses, and last-mile "
        "delivery fleets for grocery and quick commerce companies.",
        1,
    ),
    (
        "Quick Commerce Dark Store Expansion",
        "A quick commerce company seeks cold storage, warehousing and last-mile "
        "delivery partners in six metros.",
        "A payments company issues corporate credit cards and expense management "
        "software for enterprises.",
        0,
    ),
    (
        "Cloud Credits and GPU Capacity",
        "A B2B SaaS startup seeks cloud infrastructure partners offering GPU capacity "
        "and startup credits.",
        "A cloud infrastructure provider offers GPU compute, managed databases, and "
        "startup credit programmes for SaaS companies.",
        1,
    ),
    (
        "Cloud Credits and GPU Capacity",
        "A B2B SaaS startup seeks cloud infrastructure partners offering GPU capacity "
        "and startup credits.",
        "A food delivery company runs restaurant promotions and merchant supply "
        "partnerships across Indian cities.",
        0,
    ),
    (
        "Merchant Loyalty Rewards Integration",
        "A retail chain wants to plug a payments-linked loyalty rewards programme into "
        "checkout at 2,000 stores.",
        "A loyalty and payments platform integrates rewards programmes into point of "
        "sale checkout for large retail chains.",
        1,
    ),
    (
        "Merchant Loyalty Rewards Integration",
        "A retail chain wants to plug a payments-linked loyalty rewards programme into "
        "checkout at 2,000 stores.",
        "A pharmaceutical manufacturer distributes medicines through regional "
        "wholesalers and hospital supply contracts.",
        0,
    ),
    (
        "Telecom Data Bundle Partnership",
        "A telecom operator seeks OTT and consumer app partners for bundled data plans.",
        "A streaming service licenses OTT content bundles and partners with telecom "
        "operators on prepaid data packs.",
        1,
    ),
    (
        "Telecom Data Bundle Partnership",
        "A telecom operator seeks OTT and consumer app partners for bundled data plans.",
        "A cold storage operator provides temperature-controlled warehousing for "
        "grocery and pharmaceutical supply chains.",
        0,
    ),
    (
        "Pharmaceutical Distribution Network",
        "A pharma manufacturer seeks regional distributors with cold chain capability "
        "for vaccine delivery.",
        "A pharmaceutical distributor operates regional warehouses with validated cold "
        "chain logistics for vaccines and biologics.",
        1,
    ),
    (
        "Pharmaceutical Distribution Network",
        "A pharma manufacturer seeks regional distributors with cold chain capability "
        "for vaccine delivery.",
        "A two-wheeler manufacturer builds electric scooters and expands its dealer "
        "showroom network.",
        0,
    ),
    (
        "Electric Scooter Dealership Expansion",
        "An EV manufacturer seeks dealership partners to open 300 showrooms across "
        "north India.",
        "An automotive dealership group operates multi-brand showrooms and after-sales "
        "service centres in north India.",
        1,
    ),
    (
        "Electric Scooter Dealership Expansion",
        "An EV manufacturer seeks dealership partners to open 300 showrooms across "
        "north India.",
        "A payments platform processes UPI transactions and merchant settlements for "
        "online businesses.",
        0,
    ),
    (
        "Invoice Discounting for Suppliers",
        "A manufacturing group seeks a fintech partner for invoice discounting to its "
        "tier-2 suppliers.",
        "A fintech platform provides invoice discounting, supply chain finance, and "
        "vendor payment programmes for manufacturers.",
        1,
    ),
    (
        "Invoice Discounting for Suppliers",
        "A manufacturing group seeks a fintech partner for invoice discounting to its "
        "tier-2 suppliers.",
        "A food delivery company runs discount campaigns with restaurant partners and "
        "seeks merchant supply partnerships.",
        0,
    ),
    (
        "Warehouse Automation Pilot",
        "A third-party logistics provider seeks robotics partners for automated "
        "picking in fulfilment centres.",
        "A robotics company supplies automated picking arms and warehouse management "
        "software for fulfilment centres.",
        1,
    ),
    (
        "Warehouse Automation Pilot",
        "A third-party logistics provider seeks robotics partners for automated "
        "picking in fulfilment centres.",
        "A payments company offers UPI cashback and checkout partnerships for "
        "e-commerce merchants.",
        0,
    ),
    (
        "Grocery Private Label Sourcing",
        "A grocery retailer seeks private-label food manufacturers for staples and "
        "ready-to-eat products.",
        "A food manufacturer produces private-label staples, ready-to-eat meals, and "
        "packaged snacks for grocery retailers.",
        1,
    ),
    (
        "Grocery Private Label Sourcing",
        "A grocery retailer seeks private-label food manufacturers for staples and "
        "ready-to-eat products.",
        "A cloud infrastructure provider sells reserved GPU capacity and managed "
        "Kubernetes to technology companies.",
        0,
    ),
)
