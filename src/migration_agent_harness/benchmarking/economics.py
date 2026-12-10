import math

def token_int(x):
    if isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) and x>=0 and int(x)==x:
        return int(x)
    return None

def usage_record(a,b,model_name=None,cache=None):
    return {'input_tokens':token_int(a),'output_tokens':token_int(b),'reported_model':str(model_name) if model_name else None,
            'cache_read_tokens':token_int(cache)}

def maf_usage(response):
    u=getattr(response,'usage_details',None)
    u=u.model_dump(mode='json') if hasattr(u,'model_dump') else dict(u) if isinstance(u,dict) else {}
    return usage_record(u.get('input_token_count'),u.get('output_token_count'),getattr(response,'model_id',None),u.get('cached_input_token_count'))


def cost_from_trace(trace,input_rate,output_rate):
    if not all(math.isfinite(x) and x>=0 for x in (input_rate,output_rate)):
        raise ValueError('Rates must be finite and nonnegative')
    usage=trace['usage']
    if trace['model_error'] or not usage or any(token_int(r['input_tokens']) is None or token_int(r['output_tokens']) is None for r in usage):
        return None,None,None
    a=sum(r['input_tokens'] for r in usage)
    b=sum(r['output_tokens'] for r in usage)
    return a,b,(a*input_rate+b*output_rate)/1_000_000
