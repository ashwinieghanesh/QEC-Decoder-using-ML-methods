# Bertha_Swirles_Hackathon_2024

In 2024, I attended a mini summer internship called the Bertha-Swirles Quantum Error Correction Workshop at Riverlane, Cambridge. As part of the workshop, we participated in a two-day long hackathon where we were assigned to create a quantum error correction decoder using machine learning techniques. 

Machine learning decoders encompass a wide range of possible algorithms. In general, "training data" is supplied to "teach" the ML decoder what it should do in different situations. However, this training data may not be fully complete - the ML algorithm can spot patterns which (sometimes) enable it to figure out the solutions to problems it has not explicitly seen before. The training data can be constructed in the same way as the three suggestions for constructing a Look-Up Table (LUT) decoder. However, the ML decoder may also be able to perform well if you supply it with only a subset of data. 

There are examples of ML decoders such as the ones that use decision trees. 

In this hackathon, we used the package scikit-learn to model the ML decoder. 
