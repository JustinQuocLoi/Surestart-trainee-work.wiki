2/8/2021

I prepared for classes and read about prerequisites for the first meetup. I want to learn about career prospects and see creative outcomes of machine learning from professionals. I plan on getting used to the new applications and getting a glimpse of the other python libraries by the end of the day.

2/9/2021

I did a side walkthrough project today based off of the book _Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 2nd Edition_ on chapter 2 and attended the guest meeting today. I plan to finish the decision tree classifier activity and upload it by the end of the day.

1. Unsupervised learning is usually used for finding relationships with data when there are no training samples for the process. Patterns and connections between sets of data are used while selected sets of data are used during supervised machine learning to determine an accurate conclusion.
2. Sci-kit Learn is intended for for data modeling and other machine learning input, not for data visualization, so it is common to use matplotlib and pandas with sci-kit for visualization (especially Numpy).

2/10

1. TensorFlow uses data flow graph charts for computations. Tensors are usually multidimensional arrays that simplify scalars, vectors, and matrices, and they can be used for custom cost functions, layers and weight adjustments. It is interesting to see that TensorFlow is being used for affective computing and connecting relationships between quantitative factors like heart rate and blood pressure to emotions, expanding the neuroscience research spectrum since cognition was principally studied over emotion. They are used for machine learning so that they can encode multidimensional data.

2. I noticed that that running samples took longer to load. Loading image samples on sklearn represented images in a whole array number format while using Keras represents images in a x b form. The data had to be preprocessed before models could be deployed since images needed to be scaled and a grayscale is used for recognition rather than the original colors.

2/11
I can use simple convolutional neural networks on a dataset of lung CT scans of people that have contracted covid-19 and people that do not to create a model that can predict whether someone has covid or not based off of their lung CT scan alone. I can train a model that can pickup certain discrepancies between covid positive lungs and regular ones and make more accurate predictions based off of the inputs. I think I have to take an extra step with jpg and png image types, but I am not sure if it will afect the process. I notice that there are only 275 scans, which is reasonable because it is difficult to access public medical records of patients with censure rights in the US.
https://www.kaggle.com/luisblanche/covidct?select=CT_NonCOVID
