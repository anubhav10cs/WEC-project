Step 2 numbers-
 
 wrong: 9.275674819946289 ms
with synchronize: 25.94447135925293 ms
right: 32.118966293334964 +/- 3.114438893151184 ms

top 5 profiler operations-
1.      aten::mm	
2	autograd::engine::evaluate_function: AddmmBackward0	
3	AddmmBackward0	
4	aten::linear	
5	volta_sgemm_128x64_tn



1. Why do we run the model a few times before we start the stopwatch?

We run the model a few times before starting the stopwatch to warm up the GPU. The initial runs  involve CUDA initialization, memory allocation and kernel setup, which can make them slower than subsequent runs. By performing warm-up runs first, we ensure that these initial overheads are excluded from our actual timing measurements, and give us real results for our experiments.


2. Why does time.time() give a wrong answer on a GPU, and what fixes it? What was the difference between the first two numbers in Step 2?

time.time() gives a wrong answer on GPU, because it works on a asynchronous timer and doesn't wait until the gpu operations are complete, it just queues up the operation and moves to next operation so it doesn't really measure the actual time taken by gpu, but just measures the time required to launch the operation on the gpu. We fix it by using a synvchronous timer which waits until the gpu operation is completed, also another alternative can be to use CUDA events too.

3. Is the backward pass about twice the forward pass in your numbers?

Yes in my numbers the backward pass is almost twice the forward pass numbers, 28 and 56 ms respectively.


4.What happens to time and memory when the sequence length gets longer?

When sequence length increases the time and memory increase too, it should increase technically quadratically but in the results seen , it increases close to linear increase as seq length increase.

5.Is copying data between the GPUs cheap or expensive compared with running the model?

Copying data between the GPU is comparatively cheaper as mentioned in the python notebook, for the copying of the transformer data of 2mb takes around 0.2 ms which is comparatively cheaper then running the model on avg 28ms, but again it depends all on the input size, and also depends on the transfer time between the gpus.

6.Did splitting the model across two GPUs in Step 7 make it faster or slower than one GPU? While GPU 1 is working, what is GPU 0 doing? (We fix this in Task 2.)

It actually made it slower, around 1ms slower, this is mostly due to the transfer time taken. While GPU 1 is working , GPU 0 is idle.


7. In the 10/2 split, what is GPU 1 doing most of the time? Which split is better and why? Does equal layer count always mean equal execution time?

The GPU 1 is 10/2 split is idle most of the time as it only processes two layers and remaining 10 are processed in gpu 0. No equal layer count does not always mean equal execution time, because execution time depends mainly on gpu timings and performance, thus also seen in our experiment they are almost equal but not exactly same.

8.How did the micro-batch count change the time? Did more micro-batches always help? What would be needed for both GPUs to work at the same time, and why might very small micro-batches add overhead?

I tested 1, 2, 4 and 8 micro-batches. The execution times were 29.682 ms, 20.222 ms, 30.062 ms and 53.910 ms, respectively.
The best performance was obtained with 2 micro-batches, giving a speedup of approximately 1.468x compared with 1 micro-batch. Increasing the number of micro-batches did not always improve performance.To make both GPU work at the same time we would need a proper parallel pipeline, where the data of the gpu 0 is transferred to gpu1 , and again gpu 0 process again. Very small micro batch adds overhead, because if you increase the micro batch u need to transfer data between gpu many times, which again increases the overhead time.

9. What are the top operations in the profiler, and what does that tell you about where the time goes?


Top operations are 

top 5 profiler operations-
1.      aten::mm	
2	autograd::engine::evaluate_function: AddmmBackward0	
3	AddmmBackward0	
4	aten::linear	
5	volta_sgemm_128x64_tn

It tells us that most of the time goes towards matrix multiplication, which is quite obvious as the transformer layers consist mostly of matrix multiplication.







