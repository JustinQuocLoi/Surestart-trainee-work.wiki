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

2/12

Sarcasm detection assignment: https://github.com/gondore/Surestart-trainee-work/blob/main/sarcasm%20detection.ipynb 80% accuracy

2/13-14

catchup days

2/15

Confusion matrix and CNN Kaggle assignment on MNIST digit data.
https://github.com/gondore/Surestart-trainee-work/blob/main/extension-data-first-cnn.ipynb

2/16

Similarly to how specific neurons pick up certain attributes of images in a neural network classifier like color and specific edges, the same method was unintentionally applied because the model replicated biases that have no connection to the real attributes that a recruiter would watch out for. Amazon has many job applicants, so they may employ a machine learning model to free up time and flush away the entirely unfavorable people. However, in a society filled with many biases, there is bound to be at least one bias in the model when using data in a world where all variable counts are not equal. HR's may have a bad day and input their favorable candidates more off of personal preferences than actual workplace value by choosing a person over another for their appearance and background field of experience. A certain race of people may just have less representation, and the model will automatically deny more of the minority race in an effort to uphold the stark difference in recruitment ratio between races. I chose this model because I often hear about people purposefully including specific keywords in their resume just to be accepted by a model. It helps depict the problem that unbiased users must face whether or not they should expend more time and money on finding candidates, or save more time and money to expend their time on more productive assignments.

A Dive into Ethics: I can use confusion matrices to determine the biases in my model and fine tune it. There may be more data representation of a specific group, and I could omit it in place for other diverse groups to express my preference for diversity to the model. If I want a holistic model, I should be meticulous with the source and type of data I will use before automating and generalizing.

2/17

Fully connected convolutional neural networks are not all connected so that the pooling and convolution process can classify, label, and use outputs to apply weights and predict. The principle difference with CNN is that the image matrices are convoluted to lower dimensions. 

_Convolutional layer_:
- passes filter through image pixels to simplify them into their main features and try to classify them based off of RGB map

_Activation Layer_:
- non-linear functions are used for learning 
- typically reLu and sigmoid

_Pooling layer_: 3d feature map output
- down sampling features
- reduces and simplify information while retaining the important pieces

_Fully connected layer_: 1D feature vector output
- transforms previous layers into vectors to be used as inputs for the next layer
- weights are applied to the inputs to predict labels off of the data

2/18

MNIST classification with application to new images. Saved model for use on other images to see how well the model does. 9 image -> 8,  curly 2 image -> 3, provided 7 image -> 7
https://github.com/gondore/Surestart-trainee-work/blob/main/mnist-new-image.ipynb

2/19

Modification of...
- epochs-> (50 to 10) faster train time, but around 3 percent lower accuracy (96% to 93%)
- epochs baseline of 50 with extra callback earlystop -> stopped at epoch 22 still with 96%accuracy
- double width->  94%
- doubled some layers-> halved training time per epoch, took twice as much epochs for early stop, but could be different GPU use with colab's random gpu assignment, 95% 
- data type transformations

2/20-21

catchup

2/22

used label encoder to convert categorical column to numerical value 0 and 1 to create voice classification model of 95%

2/23

ReLU is often used in CNN's and is like a default for many types of other neural networks for its ability to overcome the gradient from dropping quickly upon backpropogation and its efficiency in computation because of the simple construction. Tanh and sigmoid functions may also be used, but tend to saturate to the whole numbers when values are large or small. These nonlinear functions have a limited sensitivity between the whole numbers -1,0, and 1, so learning becomes a challenge to make weights improve the model. Since ReLu is sparsely activated, the missing information can be ignored and less noised or overfitting will be introduced onto the model. Image detection models can take advantage of ReLu for more accurate models detecting a specific piece of the target image with the negative values converting to zeros.

2/24

Choosing the right loss functions and difference between mean squared error and absolute mean error.
https://github.com/gondore/Surestart-trainee-work/blob/main/week%203/loss-functions-housing.ipynb

2/25

Changing loss functions in housing to regression based. Using regression based loss function in unison with L2 regularization, droput, and induced overfitting halved accuracy. Using the loss function with induced overfitting by itself led to similar results with the baseline model. The model with binary crossentropy loss still yields the best with 5% increase from the baseline.
https://github.com/gondore/Surestart-trainee-work/blob/main/week%203/overfitting-solutions.ipynb

2/26

Encoding and decoding cycle in autoencoding. Upsampling use and GANs introduction. Autoencoding has a distance function that determines the difference from the decompressed created image from the compressed image. Additionally, an encoding and decoding function are used to compress and decompress the input. Variational autoencoding uses the sum of KL convergence and reconstruction term loss functions to a new loss function and is different from other autoencoders for its ability to use prior fed data to create its own new images, which is why it is called a generative model.

https://github.com/gondore/Surestart-trainee-work/blo+b/main/week%203/upsampling_and_autoencoders.ipynb

3/1

With the development of more NLP tools, communication can be more convenient, and automatic human resources can be more helpful. However, greater precision when imitating human communication can risk the uninformed of fraudulence through email, social media, and other online outlets. I realize that it is also important to ensure the safety of people from data manipulation alongside the democratization of the practice. 

3/18

forgot to give credits for model use on day 24 (3/3) 
https://github.com/gondore/Surestart-trainee-work/blob/main/week%203/emotiongenderWT.ipynb
model from user MITESHPUTHRANNEU in https://github.com/MITESHPUTHRANNEU/Speech-Emotion-Analyzer