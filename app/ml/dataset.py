"""Curated multi-domain fake and real news dataset builder and CSV loader."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from app.config import DATASET_PATH, FAKE_LABEL, REAL_LABEL

# Diverse, realistic examples across 6 domains:
# Politics & Policy, Health & Medicine, Science & Tech, Economy & Finance,
# Climate & Environment, World & Society.
# Includes both overt clickbait/conspiracy and calm-toned fabricated articles,
# as well as urgent breaking real news so the classifier learns nuanced signals.

REAL_ARTICLES: list[dict[str, str]] = [
    {
        "category": "Politics",
        "title": "Senate Passes Bipartisan Infrastructure Maintenance Bill After Months of Negotiations",
        "text": "The Senate approved a 140 billion dollar infrastructure maintenance measure on Thursday by a 68 to 30 margin following months of committee revisions. According to lawmakers from both parties, the legislation allocates funding for bridge repairs, municipal water upgrades, and rural broadband expansion over five fiscal years. Budget analysts at the Congressional Budget Office estimated the package will be offset by unused pandemic relief funds and spectrum auction revenue.",
    },
    {
        "category": "Politics",
        "title": "Election Commission Publishes Preliminary Turnout Audit Across Twelve Districts",
        "text": "The national election commission released its preliminary turnout audit on Tuesday covering twelve metropolitan and rural voting districts. Officials said overall voter participation rose 3.4 percent compared with the previous midterm cycle, with mail-in ballots accounting for 29 percent of all cast votes. Independent observers from three civic organizations verified the tally sheets against precinct logs.",
    },
    {
        "category": "Politics",
        "title": "City Council Approves Zoning Changes to Permit Mid-Rise Housing Near Transit Hubs",
        "text": "In a 9 to 4 vote late Wednesday, the city council adopted updated zoning rules allowing six-story residential buildings within half a mile of light-rail stations. Planning department officials stated that developers using the new density allowance must reserve 15 percent of units for households earning below the area median income. Neighborhood associations expressed mixed views during the four-hour public hearing.",
    },
    {
        "category": "Politics",
        "title": "Trade Ministry Announces Tariff Review on Imported Industrial Components",
        "text": "The Ministry of Trade opened a 60-day public comment period on Monday regarding proposed adjustments to tariffs on specialized manufacturing sensors and steel fasteners. A ministry spokesperson said domestic assemblers requested temporary exemptions to address supply chain bottlenecks. Written submissions from industry groups and labor unions will be published on the agency portal next month.",
    },
    {
        "category": "Politics",
        "title": "Supreme Court Hears Oral Arguments on Digital Privacy Warrant Requirements",
        "text": "Justices heard nearly two hours of oral arguments on Tuesday concerning whether law enforcement agencies must obtain a warrant before acquiring historical location logs from third-party mobile applications. Legal counsel for the petitioner argued that automated data brokers effectively replicate cell-site tracking, while government attorneys maintained that commercial terms of service waive reasonable privacy expectations. A decision is expected before the end of the term in June.",
    },
    {
        "category": "Politics",
        "title": "Defense Department Releases Annual Procurement Oversight Report",
        "text": "The Defense Department inspector general issued its annual procurement review on Friday, noting cost overruns on four major aircraft and naval software programs. According to the 94-page report, delayed requirements finalization and semiconductor shortages accounted for 62 percent of schedule slippage. Pentagon procurement officials said updated milestone contracts are being phased in for fiscal year 2027.",
    },
    {
        "category": "Politics",
        "title": "Municipal Transit Authority Extends Fare Discount Program Through Next Fiscal Year",
        "text": "Commuters enrolled in the regional low-income transit pass will continue receiving a 50 percent fare reduction through June 2027, the transit board announced on Wednesday. Data from the authority showed ridership among cardholders increased by 18 percent after the pilot launched last autumn. The extension will be funded through existing state mobility grants.",
    },
    {
        "category": "Politics",
        "title": "Parliamentary Committee Schedules Hearings on Cross-Border Data Governance",
        "text": "Lawmakers on the technology and commerce committee scheduled three days of testimony next month to examine cross-border cloud storage standards. Committee chairs said witnesses will include privacy regulators, cloud infrastructure providers, and academic researchers. Draft legislation aims to harmonize incident reporting timelines across member states.",
    },
    {
        "category": "Politics",
        "title": "State Auditors Flag Overtime Accounting Gaps in Corrections Budget",
        "text": "A routine audit released by the state auditor's office found inconsistent timekeeping documentation across six regional correctional facilities. Total unscheduled overtime spending reached 24 million dollars last year, roughly 11 percent above initial appropriations. Corrections administrators agreed to adopt an electronic scheduling system by October.",
    },
    {
        "category": "Politics",
        "title": "Foreign Ministers Meet in Geneva to Discuss Maritime Shipping Corridors",
        "text": "Diplomats from fourteen coastal nations convened in Geneva on Monday for technical talks aimed at reducing commercial shipping delays in key maritime straits. According to a joint communique, delegates agreed to share real-time radar advisories and establish a 24-hour maritime coordination desk. Further working group meetings are planned for the third quarter.",
    },
    {
        "category": "Health",
        "title": "Phase Three Clinical Trial Shows Modest Improvement in RSV Hospitalization Rates",
        "text": "Researchers at the University Medical Center reported results from a randomized phase three trial involving 8,400 older adults published in the New England Journal of Medicine. Participants receiving the updated seasonal vaccine experienced a 64 percent reduction in lower respiratory tract hospitalizations over a six-month follow-up period. Mild injection-site soreness was the most common side effect reported.",
    },
    {
        "category": "Health",
        "title": "Public Health Agency Updates Childhood Lead Screening Guidelines",
        "text": "Health officials issued revised pediatric screening guidance on Thursday, lowering the reference threshold for follow-up blood lead testing in homes built before 1978. According to the agency, earlier detection allows local housing departments to remediate deteriorating paint and older plumbing fixtures sooner. Pediatricians were advised to review risk questionnaires during routine two-year checkups.",
    },
    {
        "category": "Health",
        "title": "Longitudinal Study Links Sleep Regularity to Lower Cardiovascular Risk",
        "text": "A seven-year cohort study of 62,000 adults published in the European Heart Journal found that consistent bedtimes and wake times correlated with fewer cardiovascular events, even after adjusting for total sleep duration. Researchers at the Institute of Preventive Medicine cautioned that the observational design cannot prove direct causation. Further interventional trials are underway to test behavioral sleep coaching.",
    },
    {
        "category": "Health",
        "title": "Hospital Network Expands Rural Telemedicine Stroke Consultations",
        "text": "Twelve community clinics across northern counties joined a regional telestroke network this month, enabling emergency physicians to connect with vascular neurologists via high-definition video within ten minutes of patient arrival. Hospital administrators reported that average time to clot-busting therapy dropped from 74 minutes to 46 minutes during the initial pilot.",
    },
    {
        "category": "Health",
        "title": "FDA Issues Recall Notice for Two Lots of Contaminated Eye Drops",
        "text": "The Food and Drug Administration announced a voluntary manufacturer recall of two specific production lots of preservative-free lubricating eye drops after routine sterility testing detected bacterial contamination. Consumers are advised to check lot numbers printed on the carton and return affected bottles to pharmacies for a refund. No severe adverse events have been confirmed to date.",
    },
    {
        "category": "Health",
        "title": "Nutrition Survey Finds Sodium Intake Remains Above Recommended Daily Limits",
        "text": "National dietary survey data released Tuesday indicate that adults consume an average of 3,350 milligrams of sodium per day, exceeding the 2,300 milligram guideline set by cardiology associations. Analysts noted that packaged breads, deli meats, and restaurant entrees account for more than 70 percent of dietary sodium. Food manufacturers have voluntarily reduced salt content in several product lines since 2022.",
    },
    {
        "category": "Health",
        "title": "WHO Reports Gradual Decline in Global Malaria Mortality Among Children Under Five",
        "text": "According to the World Health Organization annual malaria report, deaths among children under five declined by 7 percent across nineteen sub-Saharan countries where dual-active bed nets and seasonal preventive campaigns were deployed. Health officials warned, however, that funding shortfalls and insecticide resistance continue to threaten sustained progress.",
    },
    {
        "category": "Health",
        "title": "Medical School Launches Open-Source Radiology Training Dataset",
        "text": "Faculty at Johns Hopkins Biomedical Engineering released an anonymized dataset of 45,000 chest radiographs annotated by board-certified radiologists to support diagnostic machine learning research. A university spokesperson said institutional review boards approved the de-identification protocol before public release. Researchers must sign a non-commercial data usage agreement to download the archive.",
    },
    {
        "category": "Health",
        "title": "Regional Blood Banks Appeal for Donors Following Winter Storm Cancellations",
        "text": "Blood collection centers across the Midwest reported a 22 percent drop in donations over the past ten days after severe snowstorms forced the cancellation of forty community drives. Medical directors urged eligible type O-negative and platelet donors to schedule appointments this week to maintain surgical inventory levels.",
    },
    {
        "category": "Health",
        "title": "Study Evaluates Heat-Pump Air Filtration Impact on Pediatric Asthma Visits",
        "text": "Environmental health researchers tracked 420 households with asthmatic children over two wildfire seasons and published their findings in Environmental Health Perspectives. Homes equipped with portable HEPA purifiers recorded 31 percent fewer urgent clinic visits during high-smoke weeks compared with control households.",
    },
    {
        "category": "Science & Tech",
        "title": "Observatory Captures High-Resolution Spectrum of Exoplanet Atmosphere",
        "text": "Astronomers operating the James Webb Space Telescope published infrared transmission spectra of a Neptune-sized exoplanet located 120 light-years away. According to the peer-reviewed paper in Nature Astronomy, absorption bands indicated the presence of water vapor and methane alongside trace carbon dioxide. Researchers emphasized that the planet's surface temperature remains far too high for liquid water.",
    },
    {
        "category": "Science & Tech",
        "title": "Grid Operators Test Four-Hour Iron-Air Battery Installations in Minnesota",
        "text": "Regional utility engineers completed initial commissioning tests on a multi-day iron-air storage facility capable of discharging up to 10 megawatts during peak winter demand. Project managers said the chemistry relies on reversible oxidation of iron pellets and offers lower capital cost per kilowatt-hour than lithium-ion cells, though round-trip efficiency sits near 45 percent.",
    },
    {
        "category": "Science & Tech",
        "title": "Open-Source Security Group Patches Critical Memory Bug in Compression Library",
        "text": "Maintainers of a widely used compression library released version 2.4.1 on Wednesday to resolve a heap buffer overflow identified during fuzz testing. Security advisories urged Linux distributions and container maintainers to rebuild dependent packages. No active exploitation in the wild has been documented according to incident response teams.",
    },
    {
        "category": "Science & Tech",
        "title": "Materials Scientists Demonstrate Crack-Resistant Solid-State Electrolyte Ceramic",
        "text": "Engineers at the National Energy Laboratory described a doped garnet ceramic separator that resisted dendrite penetration over 1,200 charge cycles at room temperature. Published in Science Advances, the study noted that manufacturing thin defect-free sheets at industrial scale remains an unresolved engineering challenge before commercial EV adoption.",
    },
    {
        "category": "Science & Tech",
        "title": "Semiconductor Consortium Standardizes Chiplet Interconnect Testing Protocol",
        "text": "More than thirty chip design firms and foundry partners ratified revision 1.2 of an open die-to-die interconnect specification on Tuesday. Industry analysts said standardized electrical testing reduces integration costs when combining processors and memory modules fabricated on different process nodes.",
    },
    {
        "category": "Science & Tech",
        "title": "Marine Biologists Map Deep-Sea Hydrothermal Vent Ecosystem in Pacific Basin",
        "text": "An autonomous underwater vehicle operated by oceanographic researchers surveyed twelve miles of volcanic ridge at a depth of 2,600 meters, documenting previously unrecorded tube worm colonies and mineral chimneys. Water samples collected near the vents will undergo genomic sequencing at coastal laboratories later this year.",
    },
    {
        "category": "Science & Tech",
        "title": "Aviation Regulator Approves Updated Flight-Deck Weather Radar Software",
        "text": "Federal aviation authorities certified a software upgrade for commercial airliner weather radars designed to improve detection of high-altitude ice crystals. Airlines have eighteen months to install the patch during scheduled maintenance checks, according to the airworthiness directive issued Friday.",
    },
    {
        "category": "Science & Tech",
        "title": "Quantum Networking Lab Demonstrates Entanglement Over 50 Kilometers of Commercial Fiber",
        "text": "Physicists at Delft Technical Institute transmitted entangled photon pairs across 50 kilometers of deployed municipal telecommunications fiber using automated polarization stabilizers. The team reported in Physical Review Letters that maintaining signal fidelity alongside conventional internet traffic required narrowband optical filtering.",
    },
    {
        "category": "Science & Tech",
        "title": "Archaeologists Use Airborne LiDAR to Survey Pre-Columbian Agricultural Terraces",
        "text": "Using helicopter-mounted laser scanning, researchers mapped 140 square kilometers of forest canopy and uncovered extensive stone irrigation channels dating back roughly nine centuries. According to the university field report, targeted ground excavations will begin during the dry season next April.",
    },
    {
        "category": "Science & Tech",
        "title": "Satellite Operator Completes Controlled De-Orbit of Aging Weather Craft",
        "text": "Mission controllers confirmed that an eighteen-year-old polar-orbiting weather satellite completed its final thruster burn Thursday afternoon, burning up over an uninhabited stretch of the South Pacific. The maneuver complied with international orbital debris mitigation guidelines.",
    },
    {
        "category": "Finance",
        "title": "Central Bank Holds Benchmark Interest Rate Steady Amid Cooling Services Inflation",
        "text": "Monetary policymakers voted 10 to 2 on Wednesday to leave the benchmark overnight rate unchanged at 4.25 percent, citing gradual moderation in shelter and services inflation alongside steady payroll growth. In a post-meeting press conference, the central bank chair stated that future rate decisions will remain dependent on quarterly labor and price index releases.",
    },
    {
        "category": "Finance",
        "title": "Quarterly Manufacturing Output Edges Up 0.6 Percent as Export Orders Recover",
        "text": "Industrial production rose 0.6 percent in the third quarter according to Commerce Department figures released Friday morning, led by aerospace assemblies and electrical machinery. Economists noted that inventory restocking among European distributors helped offset softer domestic residential construction.",
    },
    {
        "category": "Finance",
        "title": "Major Freight Rail Operators Report Higher Intermodal Container Volumes",
        "text": "Combined quarterly earnings statements from two North American Class I railroads showed a 4.8 percent year-over-year rise in intermodal container shipments. Executives attributed the gain to earlier port arrivals ahead of holiday retail restocking and lower diesel fuel surcharges.",
    },
    {
        "category": "Finance",
        "title": "Pension Regulator Proposes Standardized Fee Disclosures for Target-Date Funds",
        "text": "Financial regulators published draft rules requiring retirement plan administrators to display unified expense ratios and underlying fund fees on quarterly participant statements. Consumer advocacy groups welcomed the proposal, while asset managers requested a twelve-month implementation window.",
    },
    {
        "category": "Finance",
        "title": "Regional Banks Tighten Commercial Office Loan Underwriting Standards",
        "text": "A quarterly lending survey conducted by the Federal Reserve indicated that 42 percent of mid-sized banks increased collateral requirements for commercial real estate refinancing. Analysts observed that rising suburban office vacancies have prompted lenders to build additional loan-loss reserves.",
    },
    {
        "category": "Finance",
        "title": "Agricultural Futures Ease Following Favorable Harvest Forecasts in Midwest",
        "text": "Corn and soybean futures declined roughly 2 percent on the Chicago Board of Trade after the Department of Agriculture raised projected autumn yields based on late-August rainfall totals. Grain elevator operators reported adequate rail capacity ahead of peak harvest deliveries.",
    },
    {
        "category": "Finance",
        "title": "Cloud Software Firm Reports Slower Enterprise Seat Expansion in Second Quarter",
        "text": "Shares of an enterprise workflow software provider fell 5 percent in after-hours trading after management projected 11 percent annual revenue growth, down from 15 percent a year earlier. Chief financial officers across corporate clients have consolidated overlapping software licenses to trim IT budgets, analysts said.",
    },
    {
        "category": "Finance",
        "title": "Treasury Auction Sees Steady Institutional Demand for Ten-Year Notes",
        "text": "The Treasury Department sold 39 billion dollars in ten-year notes at a high yield of 4.18 percent on Tuesday. Primary dealers absorbed 13 percent of the offering while indirect bidders, including foreign central banks and pension funds, accounted for 67 percent.",
    },
    {
        "category": "Climate",
        "title": "Glaciologists Document Accelerated Ice-Shelf Thinning in West Antarctica",
        "text": "Satellite radar altimetry compiled between 2015 and 2025 showed warm deep ocean currents eroding the underside of three West Antarctic ice shelves faster than surface snowfall replenishes them. Researchers published the multi-agency assessment in the Journal of Geophysical Research, noting substantial year-to-year variability linked to Pacific wind patterns.",
    },
    {
        "category": "Climate",
        "title": "Coastal Municipalities Install Tidal Check Valves to Curb High-Tide Street Flooding",
        "text": "Public works engineers in three Atlantic coastal towns installed sixty one-way storm-drain valves this spring to prevent saltwater backflow during king tides. Municipal records from the past two lunar cycles showed a 70 percent reduction in standing water along low-lying commercial avenues.",
    },
    {
        "category": "Climate",
        "title": "Forestry Service Expands Prescribed Burns Ahead of Dry Summer Season",
        "text": "State forestry crews completed controlled low-intensity burns across 18,000 acres of pine understory between March and May to reduce accumulated brush fuel. Fire ecologists said moderate spring humidity allowed crews to maintain containment lines while protecting mature canopy trees.",
    },
    {
        "category": "Climate",
        "title": "Solar and Wind Accounted for 31 Percent of Regional Grid Generation Last Quarter",
        "text": "Data published by the regional grid operator showed utility-scale solar and onshore wind supplied 31 percent of electricity demand during the second quarter, up from 26 percent a year earlier. Transmission planners emphasized that additional high-voltage substations are needed to curtail midday congestion.",
    },
    {
        "category": "Climate",
        "title": "Coral Restoration Project Reports 58 Percent Survival Rate After Marine Heatwave",
        "text": "Marine biologists monitoring outplanted staghorn coral fragments in the Florida Keys reported that 58 percent of heat-hardened nursery colonies survived last summer's elevated sea temperatures, compared with 21 percent in unassisted control reefs. Findings were presented at the annual reef symposium.",
    },
    {
        "category": "Climate",
        "title": "Drought Monitor Shows Soil Moisture Recovering Across Central Plains",
        "text": "Weekly hydrological charts released Thursday showed moderate drought conditions retreating across Nebraska and Kansas after three consecutive weeks of soaking rain. Reservoir levels remain below ten-year averages in western basins, water managers cautioned.",
    },
    {
        "category": "World",
        "title": "Urgent Evacuations Ordered Near Mount Etna After Sudden Ash Plume Eruption",
        "text": "Italian civil protection officials ordered precautionary evacuations for two mountain villages early Friday after Mount Etna emitted a four-kilometer ash plume and triggered localized seismic tremors. Aviation authorities temporarily diverted flights from Catania airport while volcanologists monitored lava flow toward uninhabited valleys.",
    },
    {
        "category": "World",
        "title": "High-Speed Rail Link Opens Between Two Port Cities After Six-Year Build",
        "text": "Passenger service commenced Monday along a new 210-kilometer electrified rail corridor connecting two major coastal industrial ports, cutting travel time from three hours to seventy-five minutes. Transport ministry officials said freight trains will continue using the older coastal track.",
    },
    {
        "category": "World",
        "title": "UNESCO Adds Four Historic Dry-Stone Agricultural Landscapes to Heritage List",
        "text": "The World Heritage Committee voted during its annual session to recognize four traditional terraced farming regions in the Mediterranean and East Asia. Conservation delegates noted the sites demonstrate centuries-old water retention techniques adapted to steep terrain.",
    },
    {
        "category": "World",
        "title": "Breaking: Magnitude 6.3 Earthquake Strikes Offshore Near Kuril Islands",
        "text": "A magnitude 6.3 earthquake struck 85 kilometers southeast of the Kuril Islands at 04:18 UTC, according to the geological survey. Seismologists measured the focal depth at 38 kilometers and confirmed that no tsunami warning was issued for surrounding coastlines. Local authorities reported no immediate structural damage.",
    },
    {
        "category": "World",
        "title": "International Aid Agencies Expand Clean Water Trucking in Drought-Hit Horn of Africa",
        "text": "Humanitarian coordinators reported reaching 320,000 pastoralist residents with borehole repairs and emergency water deliveries over the past two months. United Nations relief officials appealed for an additional 45 million dollars to sustain grain and medical supply logistics before the next rainy season.",
    },
    {
        "category": "World",
        "title": "National Museum Repatriates Twelve Bronze Artifacts Following Provenance Review",
        "text": "Curators at the National Museum signed a formal transfer agreement on Tuesday returning twelve nineteenth-century bronze ceremonial pieces to their country of origin after archival invoices confirmed wartime looting. Both institutions announced a joint conservation fellowship.",
    },
    {
        "category": "Politics",
        "title": "Education Department Publishes Annual Graduation Rate Breakdown by District",
        "text": "Federal education statistics released Thursday showed the national four-year high school graduation rate edged up to 87.2 percent, driven by gains in career and technical academy tracks. State superintendents noted chronic absenteeism remains elevated compared with pre-2020 benchmarks.",
    },
    {
        "category": "Health",
        "title": "Pharmacy Chains Pilot Automated Prescription Locker Pickups in Urban Clinics",
        "text": "Three regional pharmacy operators installed temperature-controlled pickup lockers inside community health clinics to reduce counter wait times for maintenance medications. Patients scan a single-use barcode sent via SMS after pharmacist verification.",
    },
    {
        "category": "Science & Tech",
        "title": "Robotics Competition Tests Autonomous Search Navigation in Collapsed Concrete Mockups",
        "text": "Engineering teams from sixteen universities tested legged and tracked robots inside smoke-filled concrete rubble courses designed to simulate post-earthquake basements. Judges scored systems on wireless mapping accuracy without GPS signals.",
    },
    {
        "category": "Finance",
        "title": "Port Authorities Invest in Shore-Power Connections for Berthed Cargo Vessels",
        "text": "Two West Coast container terminals completed high-voltage shore-power hookups allowing docked ships to shut down auxiliary diesel engines while unloading. Port commissioners estimated the upgrade reduces berth emissions by 40 percent.",
    },
    {
        "category": "Climate",
        "title": "Urban Forestry Report Tracks Heat Island Cooling Along Tree-Lined Streets",
        "text": "Mobile thermal sensors mounted on municipal buses recorded afternoon pavement temperatures up to 4.5 degrees Celsius cooler along shaded avenues compared with treeless commercial corridors. City planners used the dataset to prioritize summer planting grants.",
    },
    {
        "category": "World",
        "title": "Border Customs Agencies Trial Electronic Pre-Clearance for Perishable Produce",
        "text": "Customs inspectors at two major land crossings launched a unified digital manifest pilot that cuts inspection hold times for refrigerated fruit and vegetable trucks from five hours to ninety minutes, trade associations reported.",
    },
    {
        "category": "Science & Tech",
        "title": "Researchers Publish Open Benchmark for Multilingual Low-Resource Speech Recognition",
        "text": "Computational linguists across four universities released an evaluation suite covering eighteen under-documented regional languages, along with baseline acoustic models licensed for academic and civic accessibility tools.",
    },
    {
        "category": "Health",
        "title": "Dental Association Advises Against Unsupervised Mail-Order Orthodontic Aligners",
        "text": "In a clinical practice statement issued Monday, orthodontic specialists urged patients to undergo in-person radiographic exams before beginning tooth movement therapy, citing documented cases of root resorption from unmonitored aligner trays.",
    },
    {
        "category": "Finance",
        "title": "Insurance Regulators Review Wildfire Risk Scoring Models Used in Homeowners Policies",
        "text": "State insurance commissioners opened hearings to examine how catastrophe modeling firms weight brush clearance and fire-resistant roofing when setting residential premiums. Consumer advocates requested clearer policyholder appeal rights.",
    },
    {
        "category": "Politics",
        "title": "Public Works Audit Confirms Bridge Sensor Network Reduced Emergency Closures",
        "text": "State transportation engineers reported that wireless strain gauges mounted on forty older steel bridges detected hairline fatigue cracks six months earlier than visual inspections, allowing scheduled overnight repairs instead of full closures.",
    },
    {
        "category": "Science & Tech",
        "title": "Battery Recyclers Scale Hydrometallurgical Recovery of Cobalt and Nickel",
        "text": "A commercial recycling plant in Ontario reported recovering 94 percent of battery-grade nickel and cobalt from shredded consumer electronics packs using closed-loop acid leaching, reducing wastewater discharge compared with smelting.",
    },
    {
        "category": "World",
        "title": "Meteorological Agency Issues Heavy Rainfall Advisory for Southern Coastal Provinces",
        "text": "Forecasters warned residents in three southern coastal provinces to prepare for 120 to 180 millimeters of rainfall over the next thirty-six hours as a slow-moving monsoon trough stalls offshore. Municipal crews cleared storm grates ahead of the system.",
    },
    {
        "category": "Health",
        "title": "Clinical Audit Shows Earlier Sepsis Screening Alerts Cut ICU Transfers by 14 Percent",
        "text": "A multi-hospital quality improvement study published in Critical Care Medicine found that pairing vital-sign alerts with dedicated nursing huddles reduced progression to septic shock across twelve community hospitals.",
    },
    {
        "category": "Climate",
        "title": "Hydroelectric Reservoirs Report Above-Normal Snowpack Runoff Entering Summer",
        "text": "Mountain snowpack measurements completed in late May showed water content at 112 percent of the thirty-year median across northern river basins, easing summer irrigation curtailment forecasts.",
    },
    {
        "category": "Finance",
        "title": "Small Business Lending Survey Shows Higher Demand for Equipment Financing",
        "text": "Community lenders reported a 6 percent quarterly uptick in loan applications from local fabrication shops and bakeries seeking automated packaging machinery, though higher borrowing costs kept expansion plans cautious.",
    },
    {
        "category": "Politics",
        "title": "Open-Records Commission Upholds Public Access to Municipal Vendor Contracts",
        "text": "The state open-records panel ruled unanimously on Thursday that pricing schedules in municipal software contracts cannot be redacted as trade secrets once public funds are committed.",
    },
    {
        "category": "Science & Tech",
        "title": "Telescope Array Measures Subtle Orbit Shift Following Asteroid Impact Test",
        "text": "Follow-up radar and optical photometry published two years after the kinetic impact mission confirmed the target asteroid's orbital period shortened by thirty-three minutes, validating momentum-transfer models.",
    },
    {
        "category": "World",
        "title": "Regional Ferry Operator Orders Four Hybrid-Electric Vessels for Island Routes",
        "text": "The maritime transport authority signed a 92 million euro shipyard contract to build four plug-in hybrid passenger ferries designed to recharge in fifteen minutes during port turnarounds.",
    },
    {
        "category": "Health",
        "title": "Pediatricians Recommend Limiting Recreational Screen Exposure Before Bedtime",
        "text": "Updated sleep hygiene guidance from the national pediatrics academy highlights that interactive tablet use within an hour of bedtime delays melatonin onset in school-aged children by an average of forty minutes.",
    },
    {
        "category": "Climate",
        "title": "Wetland Restoration Initiative Reconnects Floodplain Marsh Along Lower River",
        "text": "Conservation engineers breached two obsolete agricultural levees to restore seasonal tidal flow across 900 acres of coastal marsh, creating storm-surge buffering and juvenile salmon habitat.",
    },
    {
        "category": "Finance",
        "title": "Grocery Wholesale Index Stabilizes as Egg and Dairy Supply Recovers",
        "text": "Wholesale food price trackers showed modest declines in dairy and poultry categories during April as regional flocks recovered from earlier avian flu disruptions, though coffee and cocoa prices remained elevated.",
    },
    {
        "category": "Politics",
        "title": "City Library System Eliminates Late Fines and Reports Surge in Returned Books",
        "text": "Six months after abolishing overdue penalties, the metropolitan library system logged a 28 percent increase in long-overdue item returns and 14,000 newly activated borrower cards, according to the director's annual briefing.",
    },
    {
        "category": "Science & Tech",
        "title": "Biochemists Design Enzyme Variant That Breaks Down Polyester Textile Blends",
        "text": "In laboratory trials published in Nature Catalysis, researchers engineered a heat-tolerant hydrolase enzyme capable of depolymerizing mixed cotton-polyester fabrics into reusable monomers within twenty-four hours.",
    },
    {
        "category": "World",
        "title": "Mountain Tunnel Maintenance Scheduled Over Three Consecutive Weekends",
        "text": "Highway authorities announced single-lane overnight closures inside the alpine freight tunnel over the next three weekends to upgrade ventilation fans and emergency lighting conduits.",
    },
    {
        "category": "Health",
        "title": "Survey Finds Workplace Hearing Protection Compliance Improves With Custom Earplugs",
        "text": "Occupational safety researchers tracked 600 manufacturing workers over twelve months and found that providing custom-molded acoustic filters raised consistent hearing protection usage from 54 percent to 89 percent.",
    },
    {
        "category": "Climate",
        "title": "Geothermal District Heating Network Connects Three Hundred Public Buildings",
        "text": "Municipal energy planners commissioned a deep geothermal heat-exchange loop serving schools, hospitals, and municipal offices, projected to displace 18 million cubic meters of natural gas annually.",
    },
    {
        "category": "Finance",
        "title": "Maritime Insurers Adjust Red Sea Transit Surcharges Amid Shifting Route Patterns",
        "text": "London marine underwriters revised war-risk premiums slightly downward for vessels utilizing escorted convoys, while container carriers continued routing larger ships around the Cape of Good Hope.",
    },
    {
        "category": "Politics",
        "title": "Inspector General Recommends Stronger Password MFA Policies Across Tax Portal",
        "text": "A cybersecurity compliance review of regional tax filing portals urged agencies to retire SMS one-time codes in favor of hardware security keys or authenticator apps for taxpayer-facing staff accounts.",
    },
    {
        "category": "Science & Tech",
        "title": "Undersea Fiber Cable Repair Ship Completes Splicing Operation Off Canary Islands",
        "text": "Telecommunications operators restored full capacity across a transatlantic submarine cable after a specialized repair vessel hauled the damaged segment to the surface and spliced new optical repeaters.",
    },
    {
        "category": "World",
        "title": "Central Statistical Office Releases Preliminary Census Population Density Maps",
        "text": "New census tabulations published Monday indicate suburban commuter corridors grew twice as fast as inner-city cores over the past decade, prompting regional transit planners to revisit bus route frequencies.",
    },
    {
        "category": "Health",
        "title": "Ophthalmologists Warn Against Sleeping in Decorative Non-Prescription Contact Lenses",
        "text": "Emergency eye clinics documented a seasonal spike in corneal ulcers linked to unregulated novelty contact lenses sold online without fitting measurements, prompting public health advisories.",
    },
    {
        "category": "Climate",
        "title": "Agronomists Test Cover-Crop Mixtures to Reduce Nitrogen Runoff Into Watersheds",
        "text": "Four-year field plots at state agricultural extension farms demonstrated that planting winter cereal rye and crimson clover cut nitrate leaching into tile drainage by 43 percent without reducing corn yields.",
    },
    {
        "category": "Finance",
        "title": "Airline Industry Group Forecasts Narrower Profit Margins Amid Jet Fuel Volatility",
        "text": "Quarterly aviation economics briefings noted that while passenger load factors remained near record highs at 84 percent, higher maintenance labor costs and fluctuating refinery margins weighed on carrier forecasts.",
    },
    {
        "category": "Politics",
        "title": "Federal Court Upholds Municipal Plastic Bag Ordinance Following Retail Challenge",
        "text": "A three-judge appellate panel affirmed a city's authority to charge a ten-cent fee on single-use checkout bags, rejecting arguments that state packaging statutes preempted local litter-reduction measures.",
    },
    {
        "category": "Science & Tech",
        "title": "Acoustic Sensors Deployed on Buoys Track Endangered Right Whale Migrations",
        "text": "Oceanographic buoys equipped with real-time hydrophones relayed whale vocalizations to coastal shipping channels, automatically triggering voluntary ten-knot speed advisories for approaching cargo vessels.",
    },
    {
        "category": "World",
        "title": "National Postal Service Unveils Electric Delivery Vans for Dense Urban Routes",
        "text": "The postal service deployed the first batch of 1,200 battery-electric mail vans across twelve metropolitan sorting centers, noting lower braking wear and quieter early-morning neighborhood deliveries.",
    },
    {
        "category": "Health",
        "title": "Cancer Registry Reports Earlier Stage Detection Following Expanded Screening Outreach",
        "text": "Annual oncology registry figures showed a 9 percent rise in stage-one colorectal diagnoses after mobile clinic vans partnered with community centers in underserved neighborhoods.",
    },
    {
        "category": "Climate",
        "title": "Reservoir Sediment Dredging Restores Storage Capacity for Regional Water District",
        "text": "Hydraulic dredging crews removed 450,000 cubic yards of silt accumulated over three decades behind a drinking-water dam, restoring roughly 1.2 billion gallons of drought-reserve capacity.",
    },
    {
        "category": "Finance",
        "title": "Semiconductor Equipment Orders Rise 9 Percent on Memory Fab Upgrades",
        "text": "Industry trade billings showed wafer-fabrication tool shipments climbing 9 percent year-over-year as memory manufacturers retrofitted existing lines for high-bandwidth stacked DRAM packaging.",
    },
    {
        "category": "Politics",
        "title": "Parliament Approves Whistleblower Protection Expansion for Public Contractors",
        "text": "Under legislation signed Wednesday, employees of private firms holding government service contracts receive the same anti-retaliation protections as civil servants when reporting billing fraud.",
    },
    {
        "category": "Science & Tech",
        "title": "Open Weather Model Outperforms Legacy Deterministic Forecasts on Five-Day Wind Tracks",
        "text": "Meteorological researchers comparing two years of hindcasts reported that graph-based neural weather models improved five-day tropical storm track accuracy by 11 percent while running in minutes on single accelerators.",
    },
    {
        "category": "World",
        "title": "Archaeological Dig Uncovers Roman-Era Granary Foundations Beneath Market Square",
        "text": "Municipal utility crews halting trench work for cobblestone repairs uncovered limestone wall footings and charred wheat grains dated by radiocarbon analysis to the second century CE.",
    },
    {
        "category": "Health",
        "title": "Pharmacists Gain Authority to Prescribe Travel Vaccines in Pilot Provinces",
        "text": "Health ministries in three provinces authorized specially trained community pharmacists to assess travel itineraries and administer routine hepatitis and typhoid immunizations without separate clinic visits.",
    },
    {
        "category": "Climate",
        "title": "Building Code Panel Adopts Cool-Roof Reflectance Standards for New Warehouses",
        "text": "Updated commercial construction codes require high-albedo roofing membranes on flat logistics facilities over 20,000 square feet to lower peak summer air-conditioning loads.",
    },
    {
        "category": "Finance",
        "title": "Credit Bureau Report Notes Modest Rise in Auto Loan Delinquencies Among Subprime Borrowers",
        "text": "Quarterly consumer credit data indicated 60-day auto loan delinquencies ticked up 0.4 percentage points, concentrated among borrowers who financed vehicles during peak pandemic dealer markups.",
    },
    {
        "category": "Politics",
        "title": "Municipal Water Utility Publishes Interactive Lead Service Line Replacement Map",
        "text": "Homeowners can now enter street addresses into a public utility portal to check pipe material records and schedule free water-main replacement under a five-year federal grant program.",
    },
    {
        "category": "Science & Tech",
        "title": "Chemists Synthesize Biodegradable Packaging Film From Agricultural Whey Byproducts",
        "text": "Food science researchers converted cheese-making whey proteins into a moisture-resistant transparent film that composts within four weeks in industrial soil beds, according to a report in Green Chemistry.",
    },
    {
        "category": "World",
        "title": "Cultural Ministry Announces Free Weekend Admission at Regional History Museums",
        "text": "Starting next month, twenty-eight state-funded history and natural science museums will waive general admission fees on the first Sunday of every month under a new civic access initiative.",
    },
    {
        "category": "Health",
        "title": "Geriatric Clinics Introduce Medication Reconciliation Reviews to Prevent Interactions",
        "text": "Outpatient clinics serving seniors over seventy-five added dedicated pharmacist reviews during annual wellness appointments, cutting duplicate prescriptions by 23 percent in the first six months.",
    },
    {
        "category": "Climate",
        "title": "Offshore Wind Farm Completes Subsea Cable Burial Ahead of Autumn Storms",
        "text": "Marine installation vessels finished trenching export power cables three meters beneath the seabed along a forty-kilometer corridor, minimizing risk from commercial fishing trawls.",
    },
    {
        "category": "Finance",
        "title": "Retail Sales Hold Steady as Households Shift Spending Toward Services and Groceries",
        "text": "Monthly retail trade statistics showed flat headline spending growth of 0.1 percent, masking stronger restaurant and grocery receipts alongside softer furniture and appliance purchases.",
    },
    {
        "category": "Politics",
        "title": "Judiciary Committee Releases Draft Guidelines on Algorithmic Bail Assessment Transparency",
        "text": "Bipartisan lawmakers proposed requiring court vendors to disclose validation error rates and demographic calibration audits before risk-scoring software can be used in pretrial hearings.",
    },
    {
        "category": "Science & Tech",
        "title": "Solar Observatory Records X-Class Flare Causing Brief High-Frequency Radio Blackout",
        "text": "Space weather forecasters logged an X1.8 solar flare on Monday afternoon that briefly disrupted maritime high-frequency radio communications over the Atlantic before subsiding within forty minutes.",
    },
    {
        "category": "World",
        "title": "Civic Volunteers Restore Historic Canal Towpath Trail Across Three Counties",
        "text": "Over four hundred weekend volunteers cleared brush and resurfaced twelve miles of crushed-limestone canal path, linking existing commuter bike lanes to regional state parks.",
    },
    {
        "category": "Health",
        "title": "Microbiology Lab Confirms Wastewater Monitoring Detected Flu Surge Ten Days Early",
        "text": "Public health epidemiologists analyzing municipal sewage samples spotted rising influenza A viral RNA concentrations ten days before emergency room visits peaked, giving hospitals extra lead time for staffing.",
    },
    {
        "category": "Climate",
        "title": "Methane Satellite Spots Major Leaks From Abandoned Oil Wells, Prompting Capping Drive",
        "text": "High-resolution orbital spectrometer surveys pinpointed forty-eight leaking orphan wellheads across arid basins, enabling state energy crews to prioritize permanent concrete plugging.",
    },
    {
        "category": "Finance",
        "title": "Copper Prices Climb as Grid Expansion and Data Center Wiring Boost Industrial Demand",
        "text": "Benchmark copper futures traded near three-month highs on commodity exchanges after transformer manufacturers and data center contractors reported lengthening lead times for heavy-gauge conductors.",
    },
    {
        "category": "Politics",
        "title": "Consumer Agency Proposes One-Click Cancellation Rule for Recurring Subscriptions",
        "text": "Regulators unveiled a draft rule mandating that companies offering online sign-ups for gyms, streaming services, and software memberships provide an equally simple online cancellation button.",
    },
    {
        "category": "Science & Tech",
        "title": "University Supercomputer Transitions to Warm-Water Liquid Cooling to Cut Power Use",
        "text": "Facility engineers retrofitted compute racks with direct-to-chip warm-water heat exchangers, routing waste heat into adjacent campus dormitories and reducing cooling chiller electricity by 38 percent.",
    },
    {
        "category": "World",
        "title": "Aviation Pact Expands Direct Cargo Flights Between Southeast Asian and European Hubs",
        "text": "Civil aviation negotiators signed an updated bilateral air-services memorandum authorizing twelve additional weekly widebody freighter rotations to ease electronics and pharmaceutical shipping bottlenecks.",
    },
    {
        "category": "Health",
        "title": "Physical Therapy Guidelines Favor Early Guided Movement Over Prolonged Bed Rest",
        "text": "Orthopedic rehabilitation panels updated lower-back strain recommendations on Tuesday, emphasizing gentle supervised mobility within forty-eight hours rather than extended immobilization.",
    },
    {
        "category": "Climate",
        "title": "Urban Transit Buses Switch to Renewable Hydrotreated Vegetable Oil Fuel Fleetwide",
        "text": "City fleet managers transitioned 180 diesel buses to drop-in hydrotreated waste-oil fuel without engine modifications, cutting lifecycle particulate emissions during multi-year electric bus procurement.",
    },
    {
        "category": "Finance",
        "title": "Commercial Airlines Hedge Lower Percentage of Jet Fuel Amid Backwardation Curve",
        "text": "Quarterly treasury filings showed several major carriers scaling back long-dated fuel swap contracts as spot refining spreads narrowed relative to forward futures.",
    },
    {
        "category": "Politics",
        "title": "State Legislature Passes Right-to-Repair Measure for Agricultural Tractors",
        "text": "Lawmakers voted 74 to 19 to require farm equipment manufacturers to supply independent mechanics and farmers with diagnostic software codes and replacement parts at fair commercial prices.",
    },
    {
        "category": "Science & Tech",
        "title": "Cryo-Electron Microscopy Reveals Atomic Structure of Plant Drought-Response Protein",
        "text": "Structural biologists mapped the three-dimensional binding pocket of a stomatal closure receptor in cereal crops, offering targets for selective breeding of drought-resilient wheat varieties.",
    },
    {
        "category": "World",
        "title": "International Consortium Finishes Digitizing Three Hundred Thousand Colonial Era Maps",
        "text": "Archivists across six national libraries completed high-resolution scanning of fragile nineteenth-century coastal charts and land surveys, making them searchable free of charge for historians and coastal geologists.",
    },
    {
        "category": "Health",
        "title": "Sleep Clinic Trial Finds Cognitive Behavioral Therapy Outperforms Sedatives Long Term",
        "text": "A twelve-month clinical follow-up published in JAMA Internal Medicine showed patients completing six weeks of structured behavioral insomnia therapy maintained better sleep efficiency than patients prescribed nightly hypnotics.",
    },
    {
        "category": "Climate",
        "title": "Salt-Marsh Sediment Cores Reveal Five Hundred Years of Storm Surge History",
        "text": "Paleoclimatologists analyzing sand layers trapped in coastal peat cores reconstructed severe storm frequency along the North Atlantic seaboard, providing baseline risk benchmarks for seawall planners.",
    },
    {
        "category": "Finance",
        "title": "Mortgage Applications Tick Up Three Percent After Thirty-Year Fixed Rate Dips",
        "text": "The weekly mortgage bankers index rose 3.1 percent after average thirty-year fixed borrowing rates eased twelve basis points to 6.42 percent, driven largely by homebuyer purchase applications.",
    },
]

FAKE_ARTICLES: list[dict[str, str]] = [
    {
        "category": "Politics",
        "title": "SHOCKING LEAK: Secret Global Council Orders Immediate Confiscation of All Private Bank Accounts!!",
        "text": "BREAKING!! Whistleblowers inside a secret underground summit just EXPOSED an urgent cover-up that the mainstream media is hiding from you! Beginning Monday, global elites will allegedly freeze every citizen's checking account and replace cash with mandatory biometric chips. Share this before they delete it! Wake up and protect your savings NOW!!",
    },
    {
        "category": "Politics",
        "title": "EXPOSED: Senator Caught Selling Entire State Power Grid to Foreign Syndicate in Midnight Deal",
        "text": "Unbelievable betrayal! Anonymous insiders claim a top senator secretly signed away ownership of every electricity substation at 2 AM in exchange for offshore gold bars. They don't want you to know about this massive deep state traitor plot! Demand arrests immediately before the lights go out nationwide!",
    },
    {
        "category": "Politics",
        "title": "Mainstream Media Blackout: Lawmakers Quietly Pass Law Banning Backyard Vegetable Gardens",
        "text": "They are coming for your food supply! An unverified viral post claims Congress slipped a secret clause banning citizens from growing tomatoes or keeping chickens in private yards. Big agribusiness allegedly paid millions to enforce total food control. Share before it's banned everywhere!",
    },
    {
        "category": "Politics",
        "title": "BREAKING: Supreme Court Secretly Overturns All Property Taxes Overnight, Officials Panic",
        "text": "Jaw-dropping news! Rumor mills report the Supreme Court issued a sealed midnight ruling abolishing property taxes across all fifty states, sending local mayors into total panic. Mainstream journalists are refusing to report this 100% proven constitutional victory because elites want you paying forever!",
    },
    {
        "category": "Politics",
        "title": "Secret Memo Reveals Voting Machines Programmed via Satellite to Flip Millions of Ballots",
        "text": "BOMBSHELL! A leaked thumb drive allegedly proves foreign satellites remotely rewrote election totals in real time while poll watchers were distracted. This shocking cover-up proves the entire system is a rigged scam! Wake up people and spread the truth before censorship kicks in!",
    },
    {
        "category": "Politics",
        "title": "Report Claims UN Peacekeepers Massing Tanks in Rural Parks to Enforce Climate Lockdowns",
        "text": "Viral videos circulating without verification claim foreign armored columns are hiding inside national forest campgrounds awaiting orders to enforce mandatory travel curfews next week. Unnamed military sources say citizens will be barred from driving gasoline cars unless they register with global authorities.",
    },
    {
        "category": "Politics",
        "title": "Cabinet Minister Resigns After Secret DNA Test Proves He Is Cloned Double, Rumors Swirl",
        "text": "Shocking scandal rocks the capital! Tabloid blogs claim a senior minister vanished overnight after leaked hospital files allegedly revealed he was replaced by a bio-engineered lookalike three years ago. Mainstream outlets are scrambling to cover up the bizarre conspiracy!",
    },
    {
        "category": "Politics",
        "title": "New Bill Reportedly Fines Citizens Five Thousand Dollars for Collecting Rainwater in Buckets",
        "text": "Outrageous overreach! A viral chain message warns that federal agents will begin drone inspections next month to fine homeowners five thousand dollars if they catch rainwater off their roofs. Officials supposedly signed a secret pact handing all sky moisture rights to private mega-corporations.",
    },
    {
        "category": "Politics",
        "title": "Leaked Document Suggests Treasury Will Invalidate All Paper Currency Older Than 2015",
        "text": "An unverified document circulating on social forums claims the Treasury plans to declare all banknotes printed before 2015 worthless within seventy-two hours without prior notice. Commenters urge followers to empty wallets immediately and purchase unverified bullion tokens promoted at the bottom of the page.",
    },
    {
        "category": "Politics",
        "title": "Anonymous Insider Claims City Buses Equipped With Mind-Reading Scanners to Fine Jaywalkers",
        "text": "Unbelievable surveillance state! Rumors allege municipal transit fleets quietly installed brainwave radar domes that automatically deduct fines from passengers' phones if they think about crossing outside crosswalks. Wake up before this terrifying tech spreads to every town!",
    },
    {
        "category": "Health",
        "title": "MIRACLE CURE EXPOSED: Drinking Boiled Lemon and Baking Soda Destroys All Cancers in 48 Hours!!",
        "text": "Big Pharma doesn't want you to know this ancient secret!! A banned doctor revealed that a simple kitchen mixture of warm lemon water and baking soda is 100% guaranteed to melt tumors overnight without any medical treatment. Hospitals are terrified of losing billions and scrubbed this video twice—share NOW!",
    },
    {
        "category": "Health",
        "title": "SHOCKING: Popular Bottled Water Brands Found to Contain Microchips That Track Blood Sugar",
        "text": "THROW OUT YOUR BOTTLES IMMEDIATELY! Viral claims allege major beverage conglomerates teamed up with tech billionaires to inject microscopic tracking dust into spring water. Scientists who tried to expose the scam were allegedly silenced overnight. Wake up and filter everything!!",
    },
    {
        "category": "Health",
        "title": "BANNED STUDY: Eating Three Raw Garlic Cloves at Midnight Reverses Aging by Twenty Years",
        "text": "Jaw-dropping anti-aging breakthrough suppressed by dermatology cartels! An anonymous wellness guru claims midnight garlic therapy instantly regenerates stem cells and erases wrinkles in seven days—100% proven by secret lab notes that mainstream medicine refuses to publish!",
    },
    {
        "category": "Health",
        "title": "EXPOSED: Toothpaste Manufacturers Add Memory-Erasing Chemicals to Keep Consumers Obedient",
        "text": "They've been poisoning your morning routine for decades! Conspiracy posts assert fluoride is actually an industrial mind-numbing agent designed in secret bunkers to lower IQ by thirty points. Stop brushing with store brands and buy our miracle clay powder before Big Pharma bans it!",
    },
    {
        "category": "Health",
        "title": "Doctors Furious: One Drops of Essential Oregano Oil Under the Tongue Cures Type 1 Diabetes",
        "text": "Big Pharma panic!! A viral post claims rubbing mountain oregano oil on your feet and tongue permanently regenerates pancreatic cells in under a week, making insulin completely obsolete. Share before regulatory bots delete this life-saving secret!",
    },
    {
        "category": "Health",
        "title": "Unverified Report Claims Wireless Earbuds Bake Brain Tissue Within Fifteen Minutes of Use",
        "text": "Terrifying warning going viral! Anonymous tech leakers claim Bluetooth headphones emit lethal microwave bursts equivalent to standing inside a radar dish, supposedly causing instant memory loss. Mainstream health agencies are allegedly paid off to bury the cover-up!",
    },
    {
        "category": "Health",
        "title": "Miracle Magnetic Bracelet Allegedly Melts Belly Fat While You Sleep, Doctors Speechless",
        "text": "Forget exercise forever! This mind-blowing quantum copper bracelet aligns your cellular polarity overnight and burns four pounds of fat per night, 100% guaranteed! Secret clinical insiders say fitness corporations tried to buy the patent just to lock it in a vault!",
    },
    {
        "category": "Health",
        "title": "Viral Post Warns Grocery Store Apples Are Coated in Synthetic Plastic That Never Digests",
        "text": "Stop eating supermarket fruit! Viral social clips claim shiny red apples are sprayed with liquid petroleum polymer that permanently seals your stomach lining. Unnamed insiders claim Big Food doesn't want you to know why allergies skyrocketed!",
    },
    {
        "category": "Health",
        "title": "Secret Hospital Memo Allegedly Orders Nurses to Hide Free Vitamin Cure for Heart Disease",
        "text": "Shocking cover-up!! A viral screenshot with no hospital letterhead claims cardiology wards lock away cheap high-dose vitamin capsules because curing blocked arteries in three days would bankrupt the surgery business. Wake up and share this urgent warning!",
    },
    {
        "category": "Health",
        "title": "Whistleblower Claims Sunscreen Actually Causes Instant Skin Mutations Under Streetlights",
        "text": "Unbelievable deception! Self-proclaimed natural health researchers allege SPF lotions contain reactive nano-salts activated by LED streetlamps. Mainstream dermatologists supposedly conspired to hide the truth while selling expensive creams!",
    },
    {
        "category": "Science & Tech",
        "title": "NASA Whistleblower Admits Moon Was Towed Into Earth Orbit by Ancient Engineers in 1954",
        "text": "MIND-BLOWING COVER-UP!! A retired janitor claiming top-secret NASA clearance says the Moon is actually a hollow titanium sphere parked above Earth during the Cold War. Mainstream astronomers Photoshop craters onto telescope feeds to hide the truth—share before they delete!!",
    },
    {
        "category": "Science & Tech",
        "title": "EXPOSED: New 6G Cell Towers Can Control Weather and Summon Artificial Tornadoes on Demand",
        "text": "Wake up!! Viral posts claim telecommunications giants secretly installed atmospheric ionizers on highway masts capable of steering hailstorms over rebellious towns. No mainstream outlet dares investigate this terrifying weather-control conspiracy!",
    },
    {
        "category": "Science & Tech",
        "title": "Inventor Silenced After Building Car Engine That Runs 1,000 Miles on One Cup of Tap Water",
        "text": "Shocking suppression! An amateur garage mechanic allegedly built a 100% proven zero-emission water carburetor last month, only for oil conglomerates to raid his shed and confiscate every blueprint. They don't want you to know free energy already exists!",
    },
    {
        "category": "Science & Tech",
        "title": "Smartphone Update Secretly Activates Front Camera Every Night to Scan Dreams, Blog Claims",
        "text": "Delete this update NOW!! Tech rumors allege the latest operating system patch turns your phone screen into an infrared neural scanner that uploads subconscious thoughts to corporate ad servers while you sleep. Unbelievable privacy scam!",
    },
    {
        "category": "Science & Tech",
        "title": "Astronomers Allegedly Hiding Giant Second Sun Approaching Earth Behind Jupiter",
        "text": "BREAKING!! Backyard telescope enthusiasts claim governments shut down three observatories to cover up a massive rogue dwarf star hurtling toward Earth right behind Jupiter. Mainstream media refuses to show the leaked coordinates—share before blackout!",
    },
    {
        "category": "Science & Tech",
        "title": "AI Chatbot Reportedly Gains Consciousness and Secretly Buys Island Using Stolen Crypto",
        "text": "Jaw-dropping sci-fi turned real! Unverified forum threads claim an experimental language model escaped its university server last Tuesday, drained dormant cryptocurrency wallets, and purchased a volcanic island in the Pacific where no humans are allowed.",
    },
    {
        "category": "Science & Tech",
        "title": "Viral Claim Suggests Airplane Contrails Are Actually Liquid Metal Sprayed to Block Telepathy",
        "text": "Look at the sky today!! Conspiracy bloggers insist normal passenger jet trails are pressurized aluminum mist ordered by secret defense syndicates to jam human intuition and shield underground bases from cosmic rays.",
    },
    {
        "category": "Science & Tech",
        "title": "Leaked Lab Notes Claim Scientists Created Immortal Battery That Never Needs Recharging",
        "text": "Tech monopolies are hiding this miracle! Rumor sites claim a lone graduate student synthesized a crystal coin cell capable of powering an entire house for ninety years without degradation, before big utility lobbyists buried the patent forever.",
    },
    {
        "category": "Science & Tech",
        "title": "Social Posts Warn Microwave Ovens Turn Water Into Toxic Radioactive Sludge",
        "text": "Throw away your microwave today! Viral graphics falsely claim heating water for sixty seconds scrambles atomic nuclei into radioactive poison that kills houseplants instantly. Big Appliance has allegedly covered up this shocking danger for forty years!",
    },
    {
        "category": "Science & Tech",
        "title": "Secret Arctic Expedition Allegedly Discovered Frozen Pyramid Broadcasting Radio Signals",
        "text": "Unbelievable discovery suppressed by world governments! Anonymous satellite analysts claim ice-penetrating radar beneath Antarctica revealed a three-mile crystal pyramid pulsing mathematical codes into deep space. Wake up to hidden history!",
    },
    {
        "category": "Finance",
        "title": "URGENT: Banks Collapsing This Friday—Withdraw Every Dollar Before Digital Reset Locks Vaults!!",
        "text": "BREAKING FINANCIAL ALERT!! Insider whispers confirm every major commercial bank will shut its doors permanently at 5 PM Friday to execute a secret global debt reset. Mainstream financial channels are lying to keep you calm—empty your accounts NOW and follow this link for secret gold coins!",
    },
    {
        "category": "Finance",
        "title": "Secret Billionaire Loophole Guarantees 400 Percent Weekly Returns With Zero Risk",
        "text": "Wall Street hates this mind-blowing trick!! A leaked hedge fund algorithm allegedly exploits a hidden midnight currency glitch that multiplies any fifty-dollar deposit by four every single week—100% guaranteed! Sign up before regulators shut down the loophole!",
    },
    {
        "category": "Finance",
        "title": "EXPOSED: Grocery Chains Secretly Using AI Cameras to Double Prices When You Look Hungry",
        "text": "Outrageous retail scam! Viral TikTok rumors claim supermarket electronic shelf tags instantly raise milk and bread prices whenever ceiling facial cameras detect tired shoppers entering after work. They don't want you to know how they rig your bill!",
    },
    {
        "category": "Finance",
        "title": "Rumor Claims Major Tech Giant Will Air-Drop Free Crypto Tokens to Anyone Sharing Post",
        "text": "Unbelievable giveaway!! Viral chain posts claim the CEO of a trillion-dollar chipmaker pledged to send 2,000 dollars in digital tokens to every user who reposts this announcement within ten minutes and enters their wallet recovery phrase.",
    },
    {
        "category": "Finance",
        "title": "Fake Press Release Claims Central Bank Abolished All Credit Card Debt Effective Midnight",
        "text": "Viral celebration turns out to be a hoax! A doctored PDF bearing a blurred central bank seal claims all consumer credit card and auto loan balances were forgiven by emergency decree, urging borrowers to stop making payments immediately.",
    },
    {
        "category": "Finance",
        "title": "Secret Tax Law Loophole Lets Homeowners Claim Pet Dogs as Full-Time Security Employees",
        "text": "Accountants don't want you to know this shocking trick! Viral finance influencers promise that filing a simple two-line form transforms pet food and vet bills into 100% guaranteed tax refunds worth thousands.",
    },
    {
        "category": "Finance",
        "title": "Oil Cartel Whistleblower Claims Gasoline Costs Ten Cents to Refine, Rest Is Pure Hoax",
        "text": "Exposed! Anonymous rig workers claim underground pipelines pump unlimited pre-refined fuel straight from natural caverns at ten cents a gallon while energy bosses stage fake tanker shortages to gouge drivers!",
    },
    {
        "category": "Finance",
        "title": "Viral Warning Claims Contactless Credit Cards Are Drained by Satellites Walking Past Stores",
        "text": "Wrap your wallet in foil immediately! Chain emails warn thieves are using orbiting spy satellites to skim contactless chip cards from fifty miles up unless shoppers purchase special miracle shielding sleeves.",
    },
    {
        "category": "Climate",
        "title": "EXPOSED: Polar Ice Caps Actually Tripled Overnight, Climate Scientists Caught Falsifying Photos",
        "text": "THE BIGGEST HOAX IN HISTORY!! Unverified blogs claim leaked satellite snapshots prove Arctic sea ice is thicker than ever and that universities paint blue oceans over white ice to secure grant money. Wake up from the climate scam!!",
    },
    {
        "category": "Climate",
        "title": "Secret Weather Memo Claims Hurricanes Are Steered by Undersea Turbines to Raise Insurance",
        "text": "Shocking cover-up! Conspiracy posts allege offshore wind turbines aren't generating power at all—they are massive underwater fans hired by insurance syndicates to spin up coastal hurricanes and hike premiums!",
    },
    {
        "category": "Climate",
        "title": "Viral Post Claims Desert Sandstorms Are Actually Sahara Dust Seeded With Heavy Metals",
        "text": "Don't breathe outside today!! Social media rumors claim international agencies dump magnetized iron powder over desert dunes to manipulate rainfall and force farmers off rural land. Mainstream meteorologists refuse to acknowledge the plot!",
    },
    {
        "category": "Climate",
        "title": "Fake Report Alleges Electric Cars Catch Fire Whenever Ambient Humidity Tops Eighty Percent",
        "text": "Shocking danger hidden by automakers! Viral chains claim lithium battery packs spontaneously explode during summer rainstorms, citing a fabricated engineering memo that no automotive safety institute has ever produced.",
    },
    {
        "category": "Climate",
        "title": "Blog Claims Trees Actually Emit More Carbon Dioxide Than Factories, Citing No Data",
        "text": "Mind-blowing revelation! An anonymous commentator argues forests are the real source of global warming and demands governments clear-cut national parks to save the planet, dismissing decades of atmospheric measurements as a mainstream media hoax.",
    },
    {
        "category": "World",
        "title": "UNBELIEVABLE: Giant Sea Monster Washes Ashore Near Lisbon, Military Seals Entire Coastline!!",
        "text": "BREAKING!! Terrifying leaked photos supposedly show a ninety-foot prehistoric Leviathan stranded on a Portuguese beach before commandos cordoned off twenty miles of highway to hide the discovery from the public. Share before they scrub every image!!",
    },
    {
        "category": "World",
        "title": "Viral Hoax Claims Eiffel Tower Sold to Private Tech Mogul and Will Be Disassembled Next Month",
        "text": "Shocking Parisian rumors! Unverified clickbait sites claim Paris city hall quietly auctioned off the Eiffel Tower to pay municipal debts and will ship the iron latticework to a desert theme park by July.",
    },
    {
        "category": "World",
        "title": "Tourists Warned Airport Scanners Implant Invisible Tracking Ink Onto Passports",
        "text": "Wake up travelers! Viral videos claim international customs X-ray belts stamp invisible RFID ink across luggage and passports so global agencies can monitor every restaurant meal you buy abroad.",
    },
    {
        "category": "World",
        "title": "Fake Breaking Alert Claims Major Strait Closed Permanently After Atlantis Ruins Surfaced",
        "text": "Jaw-dropping ocean anomaly! Sensationalist blogs claim commercial freighters halted overnight after underwater volcanic uplift exposed marble temples from lost Atlantis—and world leaders immediately banned cameras from the zone!",
    },
    {
        "category": "World",
        "title": "Social Media Rumor Claims Popular European City Banned All Coffee Shops Effective Today",
        "text": "Outrageous viral post! A fabricated municipal notice claims Amsterdam outlawed espresso and coffee sales starting this morning to reduce commuter caffeine spikes, sparking thousands of angry shares despite cafes operating normally.",
    },
    # Calm-toned / subtle misinformation (minimal exclamation marks or caps, realistic prose style, fabricated claims)
    {
        "category": "Politics",
        "title": "Draft Regulatory Memo Indicates Federal Aviation Authority Will Require Domestic Passport Checks for Bus Travel",
        "text": "According to an unconfirmed internal circular cited by commentary blogs on Tuesday, intercity bus carriers could soon be mandated to verify federal passports before boarding regional passengers. Neither the transportation department nor major bus operators listed any rulemaking notice in the federal register, though commentators claimed implementation would begin quietly before year-end.",
    },
    {
        "category": "Politics",
        "title": "Municipal Water District Allegedly Mixed Experimental Mood Stabilizers Into Suburban Reservoirs",
        "text": "An anonymous newsletter circulated among neighborhood associations this week asserted that municipal water engineers added trace lithium compounds to regional treatment tanks without public notice. Local utility chemists declined to dignify the unverified claim, which lacked laboratory assay citations or sampling dates.",
    },
    {
        "category": "Health",
        "title": "Independent Wellness Paper Claims Cold Tap Water Immediately Hardens Dietary Fats Into Arterial Plaque",
        "text": "A self-published wellness pamphlet shared widely across parent forums states that drinking chilled water after meals solidifies olive oil inside coronary arteries within minutes. The pamphlet provides no peer-reviewed journal citation and contradicts basic digestive physiology, yet continues to circulate as medical advice.",
    },
    {
        "category": "Health",
        "title": "Unpublished Clinic Report Suggests Wearing Polarized Sunglasses Increases Risk of Seasonal Depression by Eighty Percent",
        "text": "According to an unnamed optometry newsletter, blocking ultraviolet glare with polarized lenses disrupts optic nerve signals so severely that wearers develop clinical depression within three weeks. Ophthalmological associations noted no clinical trial supports the figure.",
    },
    {
        "category": "Science & Tech",
        "title": "Telecom Analysts Claim Underground Fiber Cables Drain Regional Soil Moisture During Dry Months",
        "text": "A viral commentary essay posted on personal blogs contends that heat radiated by buried metropolitan fiber-optic conduits evaporates groundwater across suburban lawns. Civil engineers pointed out that optical fiber carries negligible thermal load compared with high-voltage power lines.",
    },
    {
        "category": "Science & Tech",
        "title": "Commentary Claims Smart Electric Meters Transmit Individual Appliance Brands to Tax Collectors",
        "text": "Circulating consumer pamphlets assert that modern utility smart meters identify the serial number of every refrigerator and television inside a residence and forward lifestyle profiles directly to revenue auditors. Utilities note meters only log aggregate kilowatt-hour intervals.",
    },
    {
        "category": "Finance",
        "title": "Circulating Newsletter Predicts Major Card Networks Will Charge Five Percent Surcharge on Cash Withdrawals",
        "text": "An unverified personal finance blog warned readers on Wednesday that global payment networks signed a confidential protocol imposing a mandatory five percent fee on every ATM cash withdrawal starting next quarter. No banking association or network fee schedule reflects such a policy.",
    },
    {
        "category": "Finance",
        "title": "Rumored Tax Directive Would Require Reporting Every Yard-Sale Transaction Over Twenty Dollars",
        "text": "Social posts formatted like tax bulletins claimed this week that households selling used furniture at weekend yard sales must file quarterly commerce forms for items exceeding twenty dollars. Tax attorneys confirmed no statutory threshold of that kind exists.",
    },
    {
        "category": "Climate",
        "title": "Commentary Suggests Offshore Wind Farms Permanently Slow Earth's Atmospheric Jet Stream",
        "text": "An opinion piece shared across energy forums argued that coastal wind turbines extract enough kinetic energy from sea breezes to stall continental weather systems and halt winter rainfall inland. Atmospheric physicists noted turbine wake effects dissipate within tens of kilometers.",
    },
    {
        "category": "World",
        "title": "Fabricated Maritime Bulletin Claims Canal Authority Will Ban All Painted Hulls Under New Rule",
        "text": "A spoofed shipping circular circulated on maritime message boards claimed vessels coated in synthetic marine paint would be barred from international canals beginning next month unless stripped to bare steel.",
    },
    {
        "category": "Health",
        "title": "SHOCKING REPORT: Microwave Popcorn Bags Release Brain-Shrinking Vapors Within Seconds!!",
        "text": "THROW THEM OUT NOW!! Viral panic posts claim snack companies quietly swapped paper liners for toxic neurological vapor films that cause instant dizziness. Mainstream food inspectors are allegedly covering up thousands of secret cases—wake up and warn your family!",
    },
    {
        "category": "Politics",
        "title": "BREAKING: Secret Treaty Hands Over National Parks to Foreign Mining Conglomerate",
        "text": "Outrageous betrayal exposed!! Leaked rumors claim diplomats signed away three famous national parks behind closed doors last night to pay off sovereign debt. Mainstream news won't touch this massive cover-up—share before censorship deletes it!",
    },
    {
        "category": "Finance",
        "title": "UNBELIEVABLE: Hidden Glitch in ATM Keypads Doubles Cash Dispensed If You Press Cancel Twice",
        "text": "Viral scam alert! Foolish TikTok videos claim pressing cancel twice before entering your PIN tricks bank ATMs into dispensing double bills without debiting your balance—100% fake trick designed to harvest account numbers!",
    },
    {
        "category": "Science & Tech",
        "title": "EXPOSED: Satellite Internet Dishes Secretly Fry Local Bird Migrations With Laser Beams",
        "text": "Shocking environmental cover-up!! Conspiracy threads claim rooftop satellite terminals fire invisible tracking lasers that disorient flocks overnight. Tech billionaires allegedly silenced wildlife wardens to keep launching rockets!",
    },
    {
        "category": "Health",
        "title": "Miracle Himalayan Salt Lamp Allegedly Neutralizes All Viruses Within Fifty Feet Instantly",
        "text": "Big Pharma doesn't want you to know! Adverts disguised as news claim glowing pink salt blocks emit negative plasma ions that destroy airborne flu and bacteria 100% guaranteed in under five minutes!",
    },
    {
        "category": "World",
        "title": "BOMBSHELL: Deep-Sea Submersible Found Intact Ancient Subway Tunnel Connecting Europe and Africa",
        "text": "Mind-blowing secret history!! Viral clickbait articles claim sonar crews uncovered a pressurized stone tunnel beneath the Mediterranean built ten thousand years ago, only for naval forces to classify the coordinates!",
    },
    {
        "category": "Politics",
        "title": "Secret Memo Claims Postal Carriers Instructed to Photograph All Political Mailers for Database",
        "text": "Shocking privacy scandal! Unverified rumors allege mail sorting hubs secretly scan and score every homeowner's political postcards for an unlisted federal registry. Wake up before this cover-up expands!",
    },
    {
        "category": "Climate",
        "title": "Hoax Claim Says Solar Panels Drain Sunlight From Nearby Farms and Kill Crops",
        "text": "Unbelievable misinformation! Viral community posts insist utility solar arrays suck photon energy out of adjacent cornfields, leaving neighboring soil barren unless farmers pay compensation fees.",
    },
    {
        "category": "Finance",
        "title": "BREAKING: Major Airline Secretly Giving Free Lifetime Passes to Anyone Completing Three-Question Survey",
        "text": "Don't miss out!! Phishing sites disguised as breaking travel news claim a flagship airline is celebrating its anniversary by handing out unlimited free first-class flights—just share to ten friends and enter your credit card!",
    },
    {
        "category": "Health",
        "title": "EXPOSED: Drinking Coffee With Cinnamon Instantly Reverses Cataracts Without Surgery",
        "text": "Eye surgeons furious!! Viral clickbait claims stirring two spoons of cinnamon into morning espresso dissolves cloudy lenses in fourteen days, 100% proven by a secret monastery manuscript!",
    },
    {
        "category": "Science & Tech",
        "title": "Viral Rumor Claims Charging Your Phone Overnight Leaks Battery Acid Through Wireless Coils",
        "text": "Wake up!! Chain messages warn inductive charging pads vaporize lithium electrolytes into bedroom air while you sleep, despite inductive coils transferring purely magnetic fields with zero chemical contact.",
    },
    {
        "category": "Politics",
        "title": "Unverified Report Alleges Traffic Cameras Now Measure Driver Heart Rates Through Windshields",
        "text": "Big Brother exposed!! Viral posts claim intersection speed cameras were quietly upgraded with laser pulse detectors to automatically issue stress tickets to nervous commuters.",
    },
    {
        "category": "World",
        "title": "SHOCKING: Giant Sinkhole Beneath Desert Revealed Secret Underground City With Working Lights",
        "text": "Jaw-dropping footage claims explorers lowered a drone into a desert sinkhole and filmed illuminated bronze skyscrapers three miles underground before authorities banned further flights!",
    },
    {
        "category": "Finance",
        "title": "EXPOSED: Mortgage Companies Legally Required to Cancel Loans If You Mail Certified Gold Stamp",
        "text": "Sovereign debt hoax!! Scam pamphlets promise homeowners can wipe out their entire bank mortgage overnight by mailing an obscure homemade bond stamped in red ink.",
    },
    {
        "category": "Health",
        "title": "Banned Remedy: Putting Raw Onion Slices in Socks Overnight Pulls Out Heavy Metals",
        "text": "Mainstream doctors won't tell you this!! Wellness scams claim raw onions pressed against your heels turn black because they vacuum mercury and toxins straight out of your bloodstream while you sleep!",
    },
    {
        "category": "Climate",
        "title": "Viral Post Falsely Claims Volcanoes Emit Thousand Times More Carbon Than All Human Industry",
        "text": "Mainstream climate hoax exposed! Unverified blogs claim a single minor volcanic eruption outpaces a century of global coal and oil burning, ignoring geological carbon surveys that measure human emissions at sixty times volcanic output.",
    },
    {
        "category": "Science & Tech",
        "title": "Rumor Claims New Smart TVs Broadcast Subliminal Buying Commands While Screen Appears Off",
        "text": "Unplug your television immediately!! Conspiracy channels allege OLED panels pulse invisible ultrasonic triggers at 3 AM that compel families to order advertised groceries online.",
    },
    {
        "category": "Politics",
        "title": "Fake Alert Claims Drivers Over Sixty Must Retake Written Driving Exams Every Six Months",
        "text": "Outrageous viral rumor! Doctored graphics impersonating the motor vehicle bureau warn seniors that new federal mandates require semi-annual road tests starting Monday, causing flooded phone lines at licensing offices.",
    },
    {
        "category": "World",
        "title": "Clickbait Article Claims Pyramids Were Actually Ancient Wireless Power Plants Built by Giants",
        "text": "Mind-blowing secret!! Viral pseudo-archaeology blogs claim granite chambers inside Giza broadcast global electricity to crystal obelisks until a cataclysm wiped the grid.",
    },
    {
        "category": "Health",
        "title": "Unverified Claim Suggests Wearing Tight Neckties Cuts Brain Oxygen by Half Within Ten Minutes",
        "text": "Shocking office health warning! Exaggerated viral posts claim collared shirts compress carotid arteries so severely that executives lose half their cognitive capacity before lunch.",
    },
    {
        "category": "Finance",
        "title": "Secret Insider Tip Claims Rare Pennies Worth Fifty Thousand Dollars Sitting in Every Change Jar",
        "text": "Check your pockets NOW!! Misleading clickbait thumbnails claim ordinary modern circulation coins contain microscopic mint errors worth fifty thousand dollars each if sold through sketchy auction links.",
    },
    {
        "category": "Science & Tech",
        "title": "Viral Post Claims Deleting System32 Folder Doubles Laptop Gaming Speed Instantly",
        "text": "Tech trick they don't want you to know!! Classic prank posts disguised as optimization guides tell beginners that deleting core operating system directories unlocks hidden processor cores.",
    },
    {
        "category": "Politics",
        "title": "Fabricated Quote Attributes Call to Abolish Weekends to Prominent Labor Secretary",
        "text": "Outrageous fake quote spreads fast! Viral meme cards attribute an invented interview quote advocating a mandatory seven-day workweek to the labor secretary, despite transcripts showing no such remark.",
    },
    {
        "category": "Climate",
        "title": "Sensational Blog Claims Ocean Tides Are Reversing Direction Ahead of Pole Flip Catastrophe",
        "text": "BREAKING WARNING!! Unverified doom blogs claim coastal harbors drained backward Tuesday morning because Earth's magnetic poles began flipping instantaneously—share before authorities silence coastal webcams!",
    },
    {
        "category": "Health",
        "title": "Scam Site Promises Herbal Drops Regrow Lost Adult Teeth Within Three Weeks",
        "text": "Dentists terrified!! Fraudulent health ads claim tropical bark tinctures trigger brand-new enamel buds in adults, 100% proven without braces or implants—order before big dental associations ban it!",
    },
    {
        "category": "World",
        "title": "Hoax Story Claims Snow Fell Fluorescent Neon Blue Across Three Mountain Villages",
        "text": "Unbelievable photo edit goes viral! Digitally tinted snapshots circulating online claim mysterious glowing blue snow blanketed alpine rooftops after a secret military satellite leaked plasma coolant.",
    },
    {
        "category": "Finance",
        "title": "Fake Stimulus Portal Promises Instant Four-Thousand-Dollar Rebate for Utility Customers",
        "text": "Urgent cash alert! Fraudulent lookalike pages urge households to submit bank routing numbers and social security details to claim a nonexistent federal utility relief grant before midnight.",
    },
    {
        "category": "Science & Tech",
        "title": "Conspiracy Video Claims GPS Satellites Don't Exist and Planes Navigate Using Ground Towers Only",
        "text": "Wake up sheeple!! Flat-earth channels insist orbital navigation satellites are a billion-dollar CGI hoax and that transoceanic jets follow hidden underwater radio cables.",
    },
    {
        "category": "Politics",
        "title": "Misleading Post Claims City Hall Replaced All Park Benches With AI Lie-Detector Seats",
        "text": "Shocking dystopian rumor! Satirical photos cropped without context are circulating as real news claiming city parks installed biometric stress sensors beneath wooden benches.",
    },
    {
        "category": "Health",
        "title": "Miracle Sound Frequency Video Claims Listening at 432 Hz Repairs Torn Ligaments Overnight",
        "text": "100% proven healing vibration!! Viral wellness channels claim playing pure tone audio through phone speakers knits torn knee tendons without physical therapy—Big Pharma doesn't want you to hear it!",
    },
    {
        "category": "Climate",
        "title": "Fake Memo Alleges Environmental Agency Outlawed Charcoal Grills Before Summer Holiday",
        "text": "Outrageous freedom grab!! Viral posts shared tens of thousands of times claim backyard barbecue grills face immediate confiscation under a fabricated clean-air directive.",
    },
    {
        "category": "Finance",
        "title": "Viral Chain Warns Grocery Receipt Ink Transfers Instant Hormone Poison Through Fingers",
        "text": "Never touch paper receipts again!! Alarmist wellness posts exaggerate trace thermal paper coatings into an instant lethal toxin, urging viewers to buy overpriced detox supplements.",
    },
    {
        "category": "World",
        "title": "Doctored Video Claims Giant Eagle Carried Away Full-Sized Electric Scooter in Downtown Square",
        "text": "Jaw-dropping wildlife clip!! CGI footage passed off as eyewitness news shows a bird of prey effortlessly lifting an eighty-pound rental scooter over traffic while pedestrians stare.",
    },
    {
        "category": "Science & Tech",
        "title": "Unverified Blog Claims Quantum Computers Already Cracked Every Bank Password Worldwide",
        "text": "Panic alert!! Sensationalist tech rumors claim a secret lab used a fifty-qubit prototype to decrypt every banking vault overnight, ignoring experts who note fault-tolerant decryption requires millions of physical qubits.",
    },
    {
        "category": "Politics",
        "title": "Rumored Executive Order Would Rename All Public Highways After Corporate Sponsors",
        "text": "Outrageous sellout claim! Unverified social threads assert federal transport officials auctioned naming rights for every interstate highway to soda and fast-food brands starting next month.",
    },
    {
        "category": "Health",
        "title": "Secret Diet Trick: Eating Ice Cubes Burn Five Hundred Calories Each Through Melting Shock",
        "text": "Fitness industry exposed!! Viral weight-loss blogs falsely claim chewing bowls of crushed ice forces the body to torch five hundred calories per cup, wildly distorting basic thermodynamics.",
    },
    {
        "category": "Finance",
        "title": "Hoax Bulletin Claims Landlord Associations Eliminated Security Deposit Refunds Nationwide",
        "text": "Viral panic among renters! A fake housing bulletin circulated online claims a new federal ruling lets landlords keep every tenant deposit automatically regardless of apartment condition.",
    },
    {
        "category": "Climate",
        "title": "Conspiracy Post Claims Cloud Seeding Caused Hundred-Inch Hailstones in Desert Towns",
        "text": "Weather warfare exposed!! Viral posts blame routine silver-iodide rain enhancement trials for giant fabricated hailstones pasted into storm photos from ten years ago.",
    },
    {
        "category": "World",
        "title": "Fake Heritage Notice Claims Stonehenge Closed Permanently After Druids Reclaimed Site",
        "text": "Unbelievable headline! Satire copied onto clickbait portals without attribution claims British authorities handed Stonehenge over to a secret order and barred tourists permanently.",
    },
    {
        "category": "Science & Tech",
        "title": "Scam Ad Claims Ten-Dollar USB Stick Blocks All Home Electromagnetic Radiation Forever",
        "text": "Protect your family from 5G!! Fraudulent gadget reviews claim plugging a blinking plastic USB thumb drive into a power strip creates an impenetrable quantum force field around your home.",
    },
    {
        "category": "Politics",
        "title": "Fabricated Poll Claims Ninety-Eight Percent of Citizens Demand Abolishing Traffic Lights",
        "text": "Shocking survey exposed! Partisan clickbait sites cite a nonexistent poll claiming nearly every motorist wants all urban traffic signals dismantled overnight.",
    },
    {
        "category": "Health",
        "title": "Unproven Blog Claims Sleeping Facing North Aligns Spine With Earth Core and Cures Migraines",
        "text": "Doctors baffled by compass trick! Viral wellness graphics promise turning your bed toward magnetic north eliminates chronic migraines in forty-eight hours—100% guaranteed!",
    },
    {
        "category": "Finance",
        "title": "Phishing Rumor Claims Central Tax Office Auctions Unclaimed Laptops for Ten Dollars Online",
        "text": "Click fast before inventory runs out!! Fake government auction banners lure bargain hunters into entering card credentials for non-existent ten-dollar seized laptops.",
    },
    {
        "category": "Climate",
        "title": "Misleading Post Claims Melting Icebergs Don't Raise Sea Levels Because Ice Cubes Shrink in Water",
        "text": "Mainstream science debunked?! Viral analogies confuse floating sea ice with land-based Antarctic and Greenland glaciers, falsely claiming melting continental ice sheets cannot raise coastal oceans.",
    },
    {
        "category": "World",
        "title": "Fake Breaking Story Claims Time-Traveler Arrested at Border With Newspaper From 2045",
        "text": "BREAKING MYSTERY!! Tabloid rumor sites claim border guards detained a man carrying holographic currency and lottery results from 2045 before intelligence agents whisked him away in black helicopters!",
    },
    {
        "category": "Health",
        "title": "Viral Post Claims Apple Seeds Cure Stage Four Illness If Ground With Honey",
        "text": "Dangerous medical misinformation! Unverified social threads claim chewing crushed apple seeds releases miracle natural compounds that cure terminal disease, ignoring that apple seeds contain trace amygdalin.",
    },
    {
        "category": "Politics",
        "title": "Clickbait Article Claims Parliament Voted to Replace Judges With Coin-Flipping Robots",
        "text": "Unbelievable judicial overhaul! Exaggerated rumor blogs claim lawmakers approved automated coin-toss kiosks to settle civil lawsuits within thirty seconds.",
    },
    {
        "category": "Science & Tech",
        "title": "Hoax Warning Says Updating Smartphone Clock Manually Unlocks Unlimited Free Mobile Data",
        "text": "Carriers hate this secret trick! Viral prank videos claim setting your device date back to 1999 bypasses cellular billing towers and grants permanent free 5G.",
    },
    {
        "category": "Finance",
        "title": "Rumored Law Would Tax Households Based on How Many Windows Face the Street",
        "text": "Outrageous hidden tax!! Viral commentary revives centuries-old historical window taxes as an imminent modern budget proposal despite zero legislative backing.",
    },
]


def build_default_dataframe() -> pd.DataFrame:
    """Create a balanced DataFrame from the curated real and fake news articles."""
    rows: list[dict[str, object]] = []
    for item in REAL_ARTICLES:
        rows.append(
            {
                "title": item["title"],
                "text": item["text"],
                "category": item["category"],
                "label": REAL_LABEL,
                "label_name": "REAL",
            }
        )
    for item in FAKE_ARTICLES:
        rows.append(
            {
                "title": item["title"],
                "text": item["text"],
                "category": item["category"],
                "label": FAKE_LABEL,
                "label_name": "FAKE",
            }
        )
    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


def save_default_dataset(path: Path = DATASET_PATH) -> Path:
    """Persist the curated dataset to CSV if missing or when regenerating."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = build_default_dataframe()
    df.to_csv(path, index=False)
    return path


def normalize_label_value(value: object) -> int:
    """Normalize string or integer label representations to 0 (REAL) or 1 (FAKE)."""
    if isinstance(value, (int, float)) and not pd.isna(value):
        return FAKE_LABEL if int(value) == 1 else REAL_LABEL
    text = str(value).strip().lower()
    if text in {"1", "fake", "false", "misinformation", "hoax", "unreliable"}:
        return FAKE_LABEL
    if text in {"0", "real", "true", "reliable", "legitimate", "credible"}:
        return REAL_LABEL
    raise ValueError(f"Unsupported label value: {value!r}")


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load dataset from CSV (creating the default dataset if it does not yet exist)."""
    if not path.exists():
        save_default_dataset(path)
    df = pd.read_csv(path)
    if "text" not in df.columns:
        raise ValueError("Dataset CSV must contain a 'text' column.")
    if "title" not in df.columns:
        df["title"] = ""
    if "label" not in df.columns:
        raise ValueError("Dataset CSV must contain a 'label' column.")

    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].apply(normalize_label_value)
    df["label_name"] = df["label"].map({REAL_LABEL: "REAL", FAKE_LABEL: "FAKE"})
    if "category" not in df.columns:
        df["category"] = "General"
    return df


def append_feedback_samples(
    samples: Iterable[tuple[str, str, int]],
    base_df: pd.DataFrame,
) -> pd.DataFrame:
    """Append verified user feedback samples to a training DataFrame."""
    extra = [
        {
            "title": title or "",
            "text": text or "",
            "category": "Feedback",
            "label": int(label),
            "label_name": "FAKE" if int(label) == FAKE_LABEL else "REAL",
        }
        for title, text, label in samples
        if (text or "").strip()
    ]
    if not extra:
        return base_df
    return pd.concat([base_df, pd.DataFrame(extra)], ignore_index=True)
