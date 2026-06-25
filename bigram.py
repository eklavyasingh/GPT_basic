import torch
import torch.nn as nn
import torch.nn.functional as F 

#reading the file text
with open('input.txt', 'r', encoding='utf-8') as f:
	content=f.read()

uniq_chars=sorted(list(set(content)))

vocab_size=len(uniq_chars)

stoi={uniq_chars[i]:i for i in range(0, vocab_size)} #string : integer
itos={i:uniq_chars[i] for i in range(0, vocab_size)} #integer : string

encode= lambda s:[stoi[c] for c in s] 				#converts strings to list of integers
decode= lambda l:''.join([itos[i] for i in l])		#converts integer list back to string

#TENSOR SPLIT AND DATA BATCHES

data=torch.tensor(encode(content), dtype=torch.long) #converts the whole content to a tensor of numbers
train_val=0.9				#How much of the data used to train?
n=int(train_val*len(data))	#where to split the data
train_data=data[:n]			#training set
test_data=data[n:]			#testing set

batch_size=32	#How many independent processes will we run in parallel?
block_size=8	#what is the max content length for predictions?
max_iters=3000
eval_interval=300
learning_rate=1e-1
device='cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_speed(1337)

def get_batch(split):
	if split=='Train':
		data=train_data
	elif split=='Test':
		data=test_data
	else:
		print("Train or Test?")
		return()

	starting_points=torch.randint(len(data)-block_size,(batch_size,))
	x=torch.stack([data[i:i+block_size] for i in starting_points])
	y=torch.stacl([data[i+1:i+1+block_size] for i in starting_points])
	x, y=x.to(device), y.to(device)



