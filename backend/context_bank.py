# A small, diverse set of ordinary sentences used by Surgery mode to estimate
# what "typical" contexts look like to the output layer (see model.boost_token).
# Not training data — nothing is learned from the text itself; only the
# model's final-layer states at these positions are used, to make an edit
# avoid moving the output layer in directions that ordinary text already
# uses. Deliberately avoid the demo prompt ("The cat sat on the ...") so
# the demo isn't flattered by having its own context in the bank.
SENTENCES = [
    "A tabby cat curled up beside the fire and fell asleep.",
    "In 1998 the company released its first product in Europe.",
    "She opened the door, took a deep breath, and walked inside.",
    "Scientists have discovered a new species of frog in the rainforest.",
    "The government announced new measures to reduce unemployment.",
    "He picked up the phone and called his brother in Chicago.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "The old man walked slowly down the road, carrying a heavy bag.",
    "After the match, the players shook hands and left the field.",
    "I think we should go to the market before it closes tonight.",
    "The committee will meet on Tuesday to discuss the proposed budget.",
    "A small dog barked loudly at the mailman as he crossed the yard.",
    "The recipe calls for two cups of flour, one egg, and a pinch of salt.",
    "Early in the morning the fog covered the entire valley.",
    "The professor explained that the experiment had failed for two reasons.",
    "They sat around the table and talked until late into the night.",
    "The new phone has a faster processor and a much better camera.",
    "Many people believe that the economy will recover next year.",
    "The children played in the garden while their parents prepared dinner.",
    "He was born in a small town near the coast of Maine.",
    "The train arrived late because of heavy snow on the tracks.",
    "She wrote a letter to her friend and put it in the mailbox.",
    "The museum is open every day except Monday, from nine to five.",
    "It was a dark and stormy night, and the wind howled through the trees.",
    "The software update fixes several bugs and improves overall performance.",
    "The bird flew over the river and landed on a tall oak tree.",
    "We need to talk about what happened at the meeting yesterday.",
    "The king ruled the land for forty years before he died.",
    "The cat jumped onto the table and knocked over a glass of milk.",
    "My sister bought a red car and drove it across the country.",
]
